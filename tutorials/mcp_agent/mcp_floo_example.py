"""
Floo remote MCP server example.

Floo (https://getfloo.com) lets you build and run production web apps with
your agent: hosting, Postgres, auth, scheduled jobs and storage, managed
through MCP. Its MCP server is remote (Streamable HTTP), so unlike the
local stdio examples in this directory there is no server process to start:
you connect straight to https://api.getfloo.com/mcp with your Floo API key.

Setup:
    export FLOO_KEY="your Floo API key"
    export OPENAI_API_KEY="your OpenAI API key"  # for the ReActAgent below

Docs: https://getfloo.com/docs/guides/mcp
"""

import os

from adalflow.core.mcp_tool import (
    MCPToolManager,
    MCPServerStreamableHttpParams,
    mcp_session_context,
)
from adalflow.components.agent import ReActAgent
from adalflow.utils import setup_env
import asyncio
import adalflow as adal

if __name__ == "__main__":
    floo_api_key = os.environ.get("FLOO_KEY")
    if not floo_api_key:
        raise SystemExit(
            "Set the FLOO_KEY environment variable to your Floo API key first: "
            "export FLOO_KEY='your Floo API key'"
        )

    server_params = MCPServerStreamableHttpParams(
        url="https://api.getfloo.com/mcp",
        headers={"Authorization": f"Bearer {floo_api_key}"},
    )

    # 1. test the tools directly from mcp connection

    async def floo_tools():
        async with mcp_session_context(server_params, name="floo") as session:
            tools = await session.list_tools()
            print(tools)
            for tool in tools.tools:
                print(f"  - {tool.name}: {tool.description}")
            return tools

    tools = asyncio.run(floo_tools())
    print(f"Floo tools available: {len(tools.tools)}")

    # To call a tool directly, pass its name and arguments, e.g.:
    #
    #     output = await session.call_tool("<tool_name>", arguments={...})
    #
    # inside the session above, the same way mcp_examples.py calls
    # "read_file" on the filesystem server.

    # 2. test the MCP tool manager with the agent
    setup_env()

    gpt_model_kwargs = {
        "model": "gpt-4o-mini",
        "temperature": 0.0,
    }

    async def test_floo_mcp_agent():
        tool_manager = MCPToolManager()
        tool_manager.add_server(
            name="floo",
            server_params=server_params,
        )
        tools = await tool_manager.get_all_tools()

        react = ReActAgent(
            max_steps=6,
            add_llm_as_fallback=True,
            tools=tools,
            model_client=adal.OpenAIClient(),
            model_kwargs=gpt_model_kwargs,
            debug=True,
        )
        query = "List the apps in my Floo account."
        output = react.call(query)
        print(output)
        final_answer = output.answer
        print(f"Final answer: {final_answer}")

    asyncio.run(test_floo_mcp_agent())
