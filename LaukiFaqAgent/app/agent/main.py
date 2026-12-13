import asyncio
import csv
import os
from functools import lru_cache
from pathlib import Path
from typing import List
from uuid import uuid4

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from langchain.agents import create_agent
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph_checkpoint_aws import AgentCoreMemorySaver, AgentCoreMemoryStore

# This helper (already in the template's model/load.py) fetches the Groq key
# from AgentCore Identity when deployed, or from .env.local when run locally.
from model.load import _get_api_key

CSV_PATH = Path(__file__).parent / "lauki_qna.csv"

# --- AgentCore Memory configuration -----------------------------------------
# The memory resource is declared in agentcore.json under the name "agentMemory".
# After `agentcore deploy`, AgentCore injects its ID into the runtime as
# MEMORY_AGENTMEMORY_ID (MEMORY_<NAME>_ID, name in uppercase).
# Locally, set this variable yourself (see the testing instructions).
MEMORY_ID = os.environ.get("MEMORY_AGENTMEMORY_ID")
REGION = (
    os.environ.get("AWS_REGION")
    or os.environ.get("AWS_DEFAULT_REGION")
    or "us-east-1"
)

# Phase 1 = short-term memory only (checkpointer). Get this working first.
# Phase 2 = flip this to True to also save turns for long-term extraction
# and retrieve facts about the user from previous sessions.
ENABLE_LONG_TERM = False

# Must match a namespace template in agentcore.json:
# "/users/{actorId}/facts"  ->  ("users", actor_id, "facts")
FACTS_NAMESPACE = ("users", "{actor_id}", "facts")

SYSTEM_PROMPT = """You are a helpful FAQ assistant with access to a knowledge base.

Your goal is to answer user questions accurately using the available tools.
You can see the earlier messages of this conversation, so use them when the
user refers to something they said or asked before.

Guidelines:
1. Start by using the search_faq tool to find relevant information
2. If the initial search doesn't provide enough info, use search_detailed_faq for more results
3. If the query is complex, use reformulate_query to search different aspects
4. Synthesize information from multiple tool calls if needed
5. Always provide a clear, concise answer based on the retrieved information
6. If you cannot find relevant information, clearly state that
7. If the message includes a "Known about this user" section, treat it as
   background from earlier conversations and personalise your answer with it

Think step-by-step and use tools strategically to provide the best answer."""


def load_faq_csv(path: Path) -> List[Document]:
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = row["question"].strip()
            a = row["answer"].strip()
            docs.append(Document(page_content=f"Q: {q}\nA: {a}"))
    return docs


@lru_cache(maxsize=1)
def get_store() -> FAISS:
    """Build the searchable FAQ index the first time it is needed.
    Doing this on the first question (not at startup) keeps startup fast."""
    docs = load_faq_csv(CSV_PATH)
    # Same embedding model as before, but run through FastEmbed (a small
    # library) instead of PyTorch, which made the deployment too large.
    emb = FastEmbedEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=0)
    chunks = splitter.split_documents(docs)
    return FAISS.from_documents(chunks, emb)


def _format(results, label: str) -> str:
    return "\n\n---\n\n".join(
        f"{label} {i + 1}:\n{doc.page_content}" for i, doc in enumerate(results)
    )


@tool
def search_faq(query: str) -> str:
    """Search the FAQ knowledge base for relevant information.
    Use this tool when the user asks questions about products, services, or policies.

    Args:
        query: The search query to find relevant FAQ entries

    Returns:
        Relevant FAQ entries that might answer the question
    """
    results = get_store().similarity_search(query, k=3)
    if not results:
        return "No relevant FAQ entries found."
    return f"Found {len(results)} relevant FAQ entries:\n\n{_format(results, 'FAQ Entry')}"


@tool
def search_detailed_faq(query: str, num_results: int = 5) -> str:
    """Search the FAQ knowledge base with more results for complex queries.
    Use this when the initial search doesn't provide enough information.

    Args:
        query: The search query
        num_results: Number of results to retrieve (default: 5)

    Returns:
        More comprehensive FAQ entries
    """
    results = get_store().similarity_search(query, k=num_results)
    if not results:
        return "No relevant FAQ entries found."
    return f"Found {len(results)} detailed FAQ entries:\n\n{_format(results, 'FAQ Entry')}"


@tool
def reformulate_query(original_query: str, focus_aspect: str) -> str:
    """Reformulate the query to focus on a specific aspect.
    Use this when you need to search for a different angle of the question.

    Args:
        original_query: The original user question
        focus_aspect: The specific aspect to focus on (e.g., "pricing", "activation", "troubleshooting")

    Returns:
        Results for the reformulated query focused on the specified aspect
    """
    reformulated = f"{focus_aspect} related to {original_query}"
    results = get_store().similarity_search(reformulated, k=3)
    if not results:
        return f"No results found for aspect: {focus_aspect}"
    return f"Results for '{focus_aspect}' aspect:\n\n{_format(results, 'Entry')}"


tools = [search_faq, search_detailed_faq, reformulate_query]


# --- Memory helpers ------------------------------------------------------------
@lru_cache(maxsize=1)
def get_memory_store():
    """Long-term memory store (only used when ENABLE_LONG_TERM is True)."""
    if not MEMORY_ID:
        return None
    return AgentCoreMemoryStore(MEMORY_ID, region_name=REGION)


def recall_facts(actor_id: str, query: str) -> str:
    """Search long-term memory for facts about this user from earlier sessions.
    Never raises: a memory problem should not break the conversation."""
    store = get_memory_store()
    if store is None:
        return ""
    try:
        namespace = tuple(p.format(actor_id=actor_id) for p in FACTS_NAMESPACE)
        hits = store.search(namespace, query=query, limit=5)
        lines = []
        for hit in hits:
            print("Long-term memory hit:", hit.value)  # inspect the real shape in the logs
            value = hit.value
            text = value.get("content") if isinstance(value, dict) else None
            lines.append(f"- {text or value}")
        return "\n".join(lines)
    except Exception as e:  # noqa: BLE001
        print(f"Long-term memory retrieval failed: {e}")
        return ""


def remember(actor_id: str, session_id: str, message) -> None:
    """Save a message as an event so AgentCore can extract long-term memories
    (semantic facts, summaries, episodes) from it in the background."""
    store = get_memory_store()
    if store is None:
        return
    try:
        store.put((actor_id, session_id), str(uuid4()), {"message": message})
    except Exception as e:  # noqa: BLE001
        print(f"Long-term memory save failed: {e}")


@lru_cache(maxsize=1)
def get_agent():
    """Create the agent on the first question, not at startup.
    When deployed, the Groq key can only be fetched while a request is
    being handled, so the model must not be created at import time."""
    model = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        api_key=_get_api_key(),
    )

    # Short-term memory: the checkpointer saves/loads the conversation state
    # for each (actor_id, thread_id) pair in AgentCore Memory.
    checkpointer = None
    if MEMORY_ID:
        checkpointer = AgentCoreMemorySaver(MEMORY_ID, region_name=REGION)
    else:
        print("WARNING: MEMORY_AGENTMEMORY_ID is not set - running WITHOUT memory.")

    return create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )


app = BedrockAgentCoreApp()


@app.entrypoint
async def invoke(payload, context):
    """Runs every time someone sends a question to the agent."""
    query = payload.get("prompt", "No prompt found in input")

    # session_id: supplied by AgentCore Runtime (the runtime session ID of the
    # invocation). Reuse the same one to continue the same conversation.
    session_id = (
        getattr(context, "session_id", None)
        or payload.get("session_id")
        or "default-session"
    )
    # actor_id: who the user is. Taken from the payload for learning purposes;
    # in production derive it from authenticated identity instead.
    actor_id = payload.get("actor_id", "default-user")

    config = {"configurable": {"thread_id": session_id, "actor_id": actor_id}}

    agent_input = query
    if ENABLE_LONG_TERM:
        facts = await asyncio.to_thread(recall_facts, actor_id, query)
        await asyncio.to_thread(remember, actor_id, session_id, HumanMessage(query))
        if facts:
            agent_input = f"{query}\n\n[Known about this user from earlier conversations:\n{facts}]"

    agent = get_agent()
    # Sync invoke in a worker thread: the AgentCore checkpointer is sync-first.
    result = await asyncio.to_thread(
        agent.invoke, {"messages": [("human", agent_input)]}, config
    )
    answer = result["messages"][-1].content

    if ENABLE_LONG_TERM:
        await asyncio.to_thread(remember, actor_id, session_id, AIMessage(answer))

    return {"result": answer, "session_id": session_id, "actor_id": actor_id}


if __name__ == "__main__":
    app.run()