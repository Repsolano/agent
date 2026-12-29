from threading import Lock
from uuid import uuid4
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, StrictBool
from agentWithTools import graph, start, resume, to_response

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"],  # your frontend
                   allow_methods=["*"], allow_headers=["*"])
lock = Lock()      # one run or approval at a time
active = set()     # runs being processed right now

class Goal(BaseModel):
    goal: str

class Approval(BaseModel):
    approval_id: str
    approved: StrictBool

def process(thread_id, action):
    with lock:
        active.add(thread_id)
        try:
            return action()
        except ValueError as e:
            raise HTTPException(409, str(e))
        finally:
            active.discard(thread_id)

@app.post("/runs")
def create_run(body: Goal):
    thread_id = str(uuid4())
    return process(thread_id, lambda: start(body.goal, thread_id))

@app.get("/runs/{thread_id}")
def get_run(thread_id: str):
    snap = graph.get_state({"configurable": {"thread_id": thread_id}})
    if not snap.values:
        raise HTTPException(404, "Run not found")
    res = to_response({**snap.values, "__interrupt__": snap.interrupts}, thread_id)
    if thread_id in active:
        res.update(status="running", approval=None, message=None)
    elif snap.next and not snap.interrupts:
        res.update(status="failed", message=None)
    return res

@app.post("/runs/{thread_id}/approval")
def approve(thread_id: str, body: Approval):
    return process(thread_id, lambda: resume(thread_id, body.approval_id, body.approved))