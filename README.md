# Day 15 Practical Lab: Helpdesk MCP Server and Memory

This project exposes a small local helpdesk service as an MCP server and uses a
Groq-powered LangGraph agent to call its tools. Ticket data is stored in
`data/mock_tickets.json`. The knowledge-base tool calls the existing Day 13
`answer_v2()` implementation in
`DAY12\Day12_RAG_Policy_Assistant\rag_v2.py` and its
`day13_chroma_db` collection; it does not create another RAG pipeline.

## Requirements and configuration

Use the project virtual environment and install its dependencies:

```powershell
Set-Location 'C:\Users\nayan\OneDrive\Desktop\Seanergy.ai\DAY15\Day15_Practical_Lab_MCP_Helpdesk'
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

The existing `.env` file must contain `GROQ_API_KEY` and `MCP_AUTH_TOKEN`.
`GROQ_MODEL` is optional and defaults to `openai/gpt-oss-120b`. The `.env` is
gitignored; do not print or commit its values. The client passes the auth token
to the child server over the local process environment. The server compares it
to the configured value before starting its stdio MCP transport.

The Day 13 RAG code and ChromaDB files must remain available at the path above.
Do not copy or modify them for this lab.

## Run the MCP server

The server uses stdio, so it waits for an MCP client and is not an HTTP endpoint.
To start it directly for an MCP Inspector session:

```powershell
.\.venv\Scripts\python.exe .\server.py
```

The agent starts and authenticates its own stdio server process automatically.
Stop a standalone server with Ctrl+C before starting another test process.

## Run the agent

```powershell
.\.venv\Scripts\python.exe .\main.py
```

The agent discovers exactly `get_ticket`, `create_ticket`, and `search_kb`.
Whenever it requests ticket creation, the terminal asks for explicit human
approval; type `yes` to approve. Any other response rejects the request.
Conversation history keeps the latest ten messages and asks the configured
Groq model to compact older messages into a running summary.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s .\tests -v
```

The tests cover MCP discovery and stdio calls, ticket lookup and validation,
ticket approval/rejection, invalid authentication, knowledge-base result
handling, and conversation recall/compaction. The knowledge-base tool test
stubs the `answer_v2()` boundary to avoid a live Groq request; the server
implementation itself imports and calls the real Day 13 `answer_v2()`.
