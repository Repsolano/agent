from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command


class State(TypedDict):
    goal: str
    draft_po: dict
    approved: bool
    result: str


def draft_po(state: State):
    # Low risk: the agent drafts freely, nothing leaves the system
    po = {
        "supplier": "PT Sumber Jaya",
        "item": "Coffee beans 5kg",
        "qty": 20,
        "total_idr": 3_000_000,
    }
    return {"draft_po": po}


def approval_gate(state: State):
    # High risk: execution stops here until a human answers
    decision = interrupt(
        {
            "action": "SEND_PURCHASE_ORDER",
            "risk": "HIGH",
            "why": "Stock will run out in 12 days",
            "preview": state["draft_po"],
        }
    )
    return {"approved": bool(decision)}


def route(state: State):
    return "send_po" if state["approved"] else "cancel"


def send_po(state: State):
    return {"result": f"PO sent to {state['draft_po']['supplier']}"}


def cancel(state: State):
    return {"result": "Rejected by human. Nothing was sent."}


builder = StateGraph(State)
builder.add_node("draft_po", draft_po)
builder.add_node("approval_gate", approval_gate)
builder.add_node("send_po", send_po)
builder.add_node("cancel", cancel)

builder.add_edge(START, "draft_po")
builder.add_edge("draft_po", "approval_gate")
builder.add_conditional_edges(
    "approval_gate", route, {"send_po": "send_po", "cancel": "cancel"}
)
builder.add_edge("send_po", END)
builder.add_edge("cancel", END)

graph = builder.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "demo-1"}}

out = graph.invoke({"goal": "Restock coffee beans"}, config)

if "__interrupt__" in out:
    request = out["__interrupt__"][0].value
    print("\nAPPROVAL NEEDED:")
    for key, value in request.items():
        print(f"  {key}: {value}")
    answer = input("\nApprove? (y/n): ").strip().lower() == "y"
    out = graph.invoke(Command(resume=answer), config)

print("\nRESULT:", out["result"])