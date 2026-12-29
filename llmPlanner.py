import os
from typing import TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL"), temperature=0)

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL"),
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
    temperature=0,
)

class Plan(BaseModel):
    steps: list[str]


class State(TypedDict):
    goal: str
    plan: list[str]


def make_plan(state: State):
    planner = llm.with_structured_output(Plan)
    result = planner.invoke(
        "You are a back-office agent for an Indonesian small business. "
        "Break this goal into 3 to 5 short, concrete sub-tasks: "
        + state["goal"]
    )
    return {"plan": result.steps}


builder = StateGraph(State)
builder.add_node("make_plan", make_plan)
builder.add_edge(START, "make_plan")
builder.add_edge("make_plan", END)

graph = builder.compile()

result = graph.invoke(
    {"goal": "Close November's books and restock items that run out in 2 weeks", "plan": []}
)
for i, step in enumerate(result["plan"], 1):
    print(i, step)