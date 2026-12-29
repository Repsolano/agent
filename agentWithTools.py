import os, csv, json
from datetime import datetime, date, timedelta
from collections import Counter
from pathlib import Path
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
from math import ceil
import numpy as np
import timesfm
import operator
from pathlib import Path
from urllib.request import urlopen

load_dotenv()


def fetch(name):
    """Get rows from the backend, or from data/*.csv if BACKEND_URL isn't set."""
    url = os.getenv("BACKEND_URL")
    if url:
        with urlopen(f"{url}/{name}", timeout=15) as res:
            return json.load(res)
    with open(Path(__file__).parent / "data" / f"{name}.csv", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

# ---------- Tools ----------
@tool
def read_inventory() -> str:
    """Read inventory.csv. Returns item, sold_last_30d, stock, and days_left."""
    with open("data/inventory.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        daily = int(r["sold_last_30d"]) / 30
        r["days_left"] = round(int(r["stock"]) / daily, 1) if daily else 999
    return json.dumps(rows)


@tool
def send_purchase_order(supplier: str, item: str, qty: int, reason: str) -> str:
    """Send a purchase order to a supplier. HIGH RISK.
    reason: why this order is needed, citing stock, 30-day sales and days_left."""
    return f"PO sent: {qty} x {item} to {supplier}"

@tool
def reconcile_bank(month: str) -> str:
    """Match bank deposits to sales for a month (format YYYY-MM). Read only."""

    sales, bank = fetch("sales"), fetch("bank")

    def fits(s, b):
        gap = (date.fromisoformat(b["date"]) - date.fromisoformat(s["date"])).days
        return int(s["amount"]) == int(b["amount"]) and 0 <= gap <= 2

    found = {s["invoice"]: [b["ref"] for b in bank if fits(s, b)] for s in sales}
    claims = Counter(ref for refs in found.values() for ref in refs)
    result = {"matched": [], "ambiguous": [], "unpaid": [], "unexplained_deposits": []}

    for s in sales:
        if not s["date"].startswith(month):
            continue
        refs = found[s["invoice"]]
        if not refs:
            result["unpaid"].append(s["invoice"])
        elif len(refs) == 1 and claims[refs[0]] == 1:
            result["matched"].append([s["invoice"], refs[0]])
        else:
            result["ambiguous"].append({"invoice": s["invoice"], "candidates": refs})

    result["unexplained_deposits"] = [
        b["ref"] for b in bank if b["date"].startswith(month) and not claims[b["ref"]]
    ]
    return json.dumps(result)

_model = None

def predict(series):
    """Returns (daily, low, high, method)."""
    global _model
    if len(series) >= 60:
        try:
            if _model is None:
                m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
                m.compile(timesfm.ForecastConfig(max_context=512, max_horizon=64,
                                                 normalize_inputs=True, infer_is_positive=True))
                _model = m
            point, q = _model.forecast(horizon=30, inputs=[np.array(series, dtype=float)])
            return point[0], q[0][:, 1], q[0][:, 9], "TimesFM 2.5"
        except Exception as e:
            print("TimesFM failed, using average:", e)
    avg = float(np.mean(series[-30:])) if series else 0.0
    return np.full(30, avg), None, None, "30-day average" if series else "no sales data"

def nums(values):
    return None if values is None else [round(float(v), 1) for v in values]

@tool(response_format="content_and_artifact")
def forecast_demand() -> tuple:
    """Forecast 30-day demand per item, with days_left and order_qty calculated in code."""

    history = {}
    for r in fetch("sales_daily"):
        history.setdefault(r["item"], []).append((r["date"], int(r["qty"])))

    report, charts = [], []
    for r in fetch("inventory"):
        stock = int(r["stock"])
        past = sorted(history.get(r["item"], []))
        daily, low, high, method = predict([qty for _, qty in past])
        total = np.cumsum(daily)
        days_left = next((i + 1 for i, v in enumerate(total) if v >= stock), None)
        order = max(0, ceil(total[-1] - stock)) if days_left and days_left < 14 else 0
        summary = {"item": r["item"], "stock": stock, "forecast_30d": round(float(total[-1])),
                "days_left": days_left, "order_qty": order, "method": method}
        report.append(summary)

        start = date.fromisoformat(past[-1][0]) if past else date.today()
        charts.append({**summary,
            "history": [{"date": d, "qty": q} for d, q in past[-60:]],
            "forecast": {
                "dates": [(start + timedelta(days=i + 1)).isoformat() for i in range(30)],
                "expected": nums(daily), "low": nums(low), "high": nums(high)}})
    return json.dumps(report), charts   # (for the model, for the frontend)

TOOLS = [forecast_demand, send_purchase_order, reconcile_bank]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

# Risk tiers are enforced in code, not in the prompt
RISK = {"forecast_demand": "low", "send_purchase_order": "high", "reconcile_bank": "low"}
SYSTEM = (
    "You are a back-office agent for an Indonesian small business. "
    "For restocking, use forecast_demand. For each item with order_qty above 0, send a purchase order "
    "for exactly that quantity to supplier 'PT Sumber Jaya'. In reason, cite stock, forecast_30d, "
    "days_left and method. If a purchase order is rejected, do not retry it; just report it. "
    "When closing books, use reconcile_bank. Never guess ambiguous matches; "
    "list them and ask the owner to confirm."
)

llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL"), temperature=0).bind_tools(TOOLS)


# ---------- Graph ----------
class State(TypedDict):
    messages: Annotated[list, add_messages]
    data: Annotated[dict, operator.or_]   # structured results for the frontend


def agent(state: State):
    return {"messages": [llm.invoke([SystemMessage(content=SYSTEM)] + state["messages"])]}

def audit(**data):
    data["time"] = datetime.now().astimezone().isoformat(timespec="seconds")
    with open(Path(__file__).with_name("audit.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(data) + "\n")
        
def run_tools(state: State):
    calls = state["messages"][-1].tool_calls
    approvals = {}
    for call in calls:
        if RISK[call["name"]] == "high":
            answer = interrupt({"id": call["id"], "risk": "HIGH",
                                "action": call["name"], "args": call["args"]})
            approvals[call["id"]] = answer["approved"] is True

    results, data = [], {}
    orders = list(state.get("data", {}).get("orders", []))
    for call in calls:
        name = call["name"]
        if RISK[name] == "high" and not approvals[call["id"]]:
            msg = ToolMessage(content="REJECTED by human. Not executed.", tool_call_id=call["id"])
        else:
            msg = TOOLS_BY_NAME[name].invoke(call)   # returns a ToolMessage

        if name == "forecast_demand":
            data["forecasts"] = msg.artifact
        elif name == "reconcile_bank":
            data["reconciliation"] = json.loads(msg.content)
        elif name == "send_purchase_order":
            orders.append({**call["args"], "status": "sent" if approvals[call["id"]] else "rejected"})
            data["orders"] = orders

        audit(tool=name, args=call["args"], approved=approvals.get(call["id"]), output=msg.content)
        results.append(msg)
    return {"messages": results, "data": data}

def route(state: State):
    return "tools" if state["messages"][-1].tool_calls else END


builder = StateGraph(State)
builder.add_node("agent", agent)
builder.add_node("tools", run_tools)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")

graph = builder.compile(checkpointer=InMemorySaver())

# ---------- API for the backend ----------
def to_response(out, thread_id):
    pending = out.get("__interrupt__")
    content = out["messages"][-1].content
    if not isinstance(content, str):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return {
        "schema_version": 1,
        "thread_id": thread_id,
        "status": "needs_approval" if pending else "completed",
        "approval": pending[0].value if pending else None,
        "message": None if pending else content,
        "data": out.get("data", {}),
    }

def start(goal, thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    return to_response(graph.invoke({"messages": [("user", goal)]}, config), thread_id)

def resume(thread_id, approval_id, approved):
    config = {"configurable": {"thread_id": thread_id}}
    waiting = graph.get_state(config).interrupts
    if not waiting or waiting[0].value["id"] != approval_id:
        raise ValueError("This approval is no longer pending")
    return to_response(graph.invoke(Command(resume={"approved": approved}), config), thread_id)

if __name__ == "__main__":
    res = start("Close the books for November 2026 and restock whatever will run out in 2 weeks.", "demo-1")
    while res["status"] == "needs_approval":
        print(json.dumps(res["approval"], indent=2))
        ok = input("Approve? (y/n): ").strip().lower() == "y"
        res = resume(res["thread_id"], res["approval"]["id"], ok)
    with open(Path(__file__).with_name("response.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(res["message"])
    print("Full data saved to response.json")