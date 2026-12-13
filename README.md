@'
# Customer Service AI Agent on Amazon Bedrock AgentCore

A customer service FAQ agent for "Lauki", built step by step as part of an Amazon Bedrock AgentCore crash course. The agent answers customer questions using a Q&A dataset, and is built up in stages from a local prototype to a deployed agent with memory.

## What's in this project

- `00_langgraph_agent.py`: the first version, a local agent built with LangGraph
- `01_agentcore_runtime.py`: the agent adapted to run on AgentCore Runtime
- `02_agentcore_memory.py`: adds AgentCore Memory, so the agent remembers users and past conversations
- `lauki_qna.csv`: the question-and-answer data the agent uses
- `LaukiFaqAgent/`: the deployable AgentCore project
  - `agentcore/`: AgentCore configuration (`agentcore.json`, `aws-targets.json`) and the CDK infrastructure code
  - `app/agent/`: the agent application code (`main.py`, `parse.py`, `memory/`, `model/`) and its Dockerfile

## Memory setup

The agent uses two kinds of AgentCore Memory, configured in `LaukiFaqAgent/agentcore/agentcore.json`:

- **Semantic memory**: stores facts about each user
- **Episodic memory**: stores past conversation sessions, with reflections across them

## Requirements

- Python (see `.python-version`)
- [uv](https://docs.astral.sh/uv/) for installing dependencies
- An AWS account with access to Amazon Bedrock and AgentCore
- AWS credentials configured on your computer

## How to run

1. Install dependencies:

       uv sync

2. Create a `.env` file in the project's top folder with your own keys and settings. This file is private and is not uploaded to GitHub.

3. Run a script, for example:

       uv run python 00_langgraph_agent.py

## Security note

Files such as `.env` and `.env.local` hold secrets and are deliberately excluded from this repository through `.gitignore`. Never commit them.

## Author

Dulanmi Himansa De Silva
'@ | Set-Content README.md -Encoding utf8
