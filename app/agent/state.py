"""AgentState: the one object that flows through every node of the graph.

Each node receives the current state and returns a *partial update* (a dict with
only the keys it changed). LangGraph merges that update into the state:

  messages          has a reducer (`add_messages`): returned messages are APPENDED
                    to the list (or replace a message with the same id). Without it,
                    each node would overwrite the whole conversation.
  sql_queries       no reducer: the returned value REPLACES the old one. The guard
  tools_used        resets these at the start of every question, and the tools node
  tool_calls_count  writes the extended lists / increased count. So they always
                    describe the CURRENT question, while `messages` keeps the whole
                    thread (that is what gives follow-up questions their memory).
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    sql_queries: list[str]  # every run_sql query for the current question, for transparency
    tools_used: list[dict]  # every tool call for the current question: {"name": ..., "args": {...}}
    tool_calls_count: int  # tool calls made for the current question
