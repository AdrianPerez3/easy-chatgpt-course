# © 2026 Marc Alier i Forment, UPC. Adapted by Adrian Perez Anguita for W3-Ex2.
# CC BY-NC-SA 4.0. Based on demos 02 and 03, see README for source links.
"""Measure the first request separately from the answer after tool execution."""

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import OpenAI

MODEL = os.getenv("MODEL", "ministral-3-8k")
BASE_URL = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:11434/v1")
FRANCE = "what is the capital of France?"
PUP = "what is the top speed of the Pallet Pup?"

# --- Tool schemas exposed to the model (OpenAI function-calling) ---------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "wget",
            "description": "Fetch the content of a URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL to fetch."},
                    "flags": {
                        "type": "string",
                        "description": "Ignored; kept for compatibility.",
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute_sql",
            "description": "Run one SQL statement against local SQLite db (database.db). "
            "SELECT returns rows; CREATE/INSERT/UPDATE/DELETE return affected-row count.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The SQL statement."}
                },
                "required": ["query"],
            },
        },
    },
]

SYSTEM = (
    "You are a data-collection assistant. Use wget to fetch URLs and "
    "execute_sql to store data in SQLite (database.db). Work step by step: "
    "fetch, create a table, insert rows, then answer in plain text."
)


def plain(client):
    # Stop after the first response. The baseline must never fetch URLs or run SQL.
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": FRANCE},
    ]
    resp = client.chat.completions.create(
        model=MODEL, messages=messages, tools=TOOLS, temperature=0.2
    )
    print(f"prompt_tokens: {resp.usage.prompt_tokens}")
    return reading(resp)


def reading(resp):
    msg = resp.choices[0].message
    count = resp.usage.prompt_tokens
    if type(count) is not int or count < 1:
        raise ValueError("No valid prompt token count")
    return dict(
        prompt_tokens=count,
        answer=msg.content,
        requested=[t.function.name for t in (msg.tool_calls or [])],
    )


def to_openai_tool(t):
    """An MCP tool's registry entry IS an OpenAI tool schema, almost verbatim."""
    return {
        "type": "function",
        "function": {
            "name": t.name,
            "description": t.description or "",
            "parameters": t.inputSchema,
        },
    }


async def mcp_run(client, prompt, size):
    args = [str(Path(__file__).with_name("server.py"))]
    if size == 6:
        args.append("--six")
    server = StdioServerParameters(command=sys.executable, args=args)
    async with stdio_client(server) as streams:
        async with ClientSession(*streams) as session:
            await session.initialize()
            tools = [to_openai_tool(t) for t in (await session.list_tools()).tools]
            if len(tools) != size:
                raise ValueError("Unexpected registry size")
            messages = [{"role": "user", "content": prompt}]
            calls = []
            for _ in range(3):
                resp = client.chat.completions.create(
                    model=MODEL, messages=messages, tools=tools
                )
                print(f"prompt_tokens: {resp.usage.prompt_tokens}")
                calls.append(reading(resp))
                msg = resp.choices[0].message
                if not msg.tool_calls:
                    return calls
                if prompt != PUP or len(calls) != 1 or len(msg.tool_calls) != 1:
                    raise ValueError("Unexpected tool request in this condition")
                tc = msg.tool_calls[0]
                data = json.loads(tc.function.arguments)
                if (
                    tc.function.name != "get_robot_spec"
                    or data["model"].strip().lower() != "pallet pup"
                ):
                    raise ValueError("Expected the Pallet Pup lookup")
                result = await session.call_tool(tc.function.name, data)
                body = "".join(getattr(c, "text", "") for c in result.content)
                if result.isError or "2.4 m/s" not in body:
                    raise ValueError("Lookup failed")
                calls[-1]["result"] = body
                messages.append(msg.model_dump(exclude_none=True))
                messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": body}
                )
    raise ValueError("Loop did not finish")


def summarize(runs):
    used = runs["used"]
    if (
        len(used) != 2
        or used[0]["requested"] != ["get_robot_spec"]
        or "2.4 m/s" not in used[0].get("result", "")
        or used[1]["requested"]
        or "2.4" not in (used[1]["answer"] or "")
    ):
        raise ValueError("The speed must come from the tool")
    for name in ("unused", "six", "control"):
        (row,) = runs[name]
        if row["requested"] or "paris" not in (row["answer"] or "").lower():
            raise ValueError(f"{name} must answer Paris without tools")
    counts = {k: v[0]["prompt_tokens"] for k, v in runs.items()}
    return dict(
        first=counts,
        added_five=counts["six"] - counts["unused"],
        estimate_10x50=500 * (counts["six"] - counts["control"]),
    )


async def measure(client):
    runs = {"baseline": [plain(client)]}
    for name, question, size in [
        ("used", PUP, 1),
        ("unused", FRANCE, 1),
        ("six", FRANCE, 6),
    ]:
        print(name)
        runs[name] = await mcp_run(client, question, size)
    # Diagnostic only. The same France history as the MCP runs, with tools omitted.
    resp = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": FRANCE}]
    )
    runs["control"] = [reading(resp)]
    return dict(model=MODEL, runs=runs, **summarize(runs))


if __name__ == "__main__":
    with OpenAI(
        base_url=BASE_URL, api_key=os.getenv("OPENAI_API_KEY", "ollama"), max_retries=0
    ) as client:
        results = asyncio.run(measure(client))
    data = json.dumps(results, ensure_ascii=False, indent=2)
    print(data)
    Path("part1.json").write_text(data + "\n")
