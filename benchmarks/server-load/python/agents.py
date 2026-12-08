"""W1 for the Python LangGraph Agent Server: `create_react_agent` with two tools.

A run makes three model calls (`lookup`, `calculate`, the answer). The model is the mock at
$BENCH_MODEL_URL. The Quantum Agent twin is ../server/src/main.rs.
"""

from __future__ import annotations

import os

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

W1_PROMPT = "[w1] You are a support assistant. Look facts up with `lookup` and compute with `calculate`, then answer briefly."

FACTS = {
    "billing": "Invoices are issued on the first business day of each month.",
    "refund": "Refunds are processed within 5 business days.",
    "plan": "The team plan includes 12 seats.",
}


@tool
def lookup(topic: str) -> str:
    """Look up a support fact (billing, refund, plan)."""
    t = topic.lower()
    return next((v for k, v in FACTS.items() if k in t), "No fact recorded for that topic.")


@tool
def calculate(expression: str) -> str:
    """Multiply two integers written as `a*b`."""
    a, _, b = expression.partition("*")
    try:
        return str(int(a) * int(b))
    except ValueError:
        return "Error: expected a*b"


model = ChatOpenAI(
    base_url=os.environ.get("BENCH_MODEL_URL", "http://127.0.0.1:2690/v1"),
    model="scripted",
    api_key="unused",
    temperature=0,
    timeout=300,
)

w1 = create_react_agent(model, [lookup, calculate], prompt=W1_PROMPT)
