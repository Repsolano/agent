from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class State(TypedDict):
    goal: str
    plan: list[str]
    log: list[str]


def make_plan(state: State):
    return {"plan": ["pull sales", "reconcile", "check stock"]}


def run_steps(state: State):
    return {"log": [f"done: {step}" for step in state["plan"]]}


builder = StateGraph(State)
builder.add_node("make_plan", make_plan)
builder.add_node("run_steps", run_steps)
builder.add_edge(START, "make_plan")
builder.add_edge("make_plan", "run_steps")
builder.add_edge("run_steps", END)

graph = builder.compile()

result = graph.invoke({"goal": "close November books", "plan": [], "log": []})
print(result)