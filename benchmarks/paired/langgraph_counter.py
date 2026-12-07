import asyncio
from time import perf_counter_ns
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph


class Counter(TypedDict):
    count: int


async def increment(state: Counter) -> Counter:
    return {"count": state.get("count", 0) + 1}


async def main() -> None:
    builder = StateGraph(Counter)
    builder.add_node("increment", increment)
    builder.add_edge(START, "increment")
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "bench"}}
    start = perf_counter_ns()
    for expected in range(1, 101):
        state = await graph.ainvoke({}, config)
        if state["count"] != expected:
            raise RuntimeError(f"expected count {expected}, got {state}")
    checkpoint = await graph.aget_state(config)
    if checkpoint.values["count"] != 100:
        raise RuntimeError("final checkpoint did not contain 100")
    elapsed_ns = perf_counter_ns() - start
    print("backend,trial,operations,elapsed_ns,failures")
    print(f"memory,1,100,{elapsed_ns},0")


if __name__ == "__main__":
    asyncio.run(main())
