-------------------------agent.py-------------------------------------------------------------
from config import FALLBACK, NOTE_PROMPT, POLICY_PROMPT
from knowledge import retrieve
from tools import make_tools, missing_fields, parse_request, run_tool


def make_message(sender, receiver, task, payload):
    return {
        "from": sender,
        "to": receiver,
        "task": task,
        "payload": dict(payload),
    }


class PolicyAgent:
    name = "policy"

    def __init__(self, llm, embedder, index):
        self.llm = llm
        self.embedder = embedder
        self.index = index

    def handle(self, message):
        question = message["payload"]["question"]
        hits = retrieve(self.index, question, self.embedder)
        if not hits:
            return {
                "from": self.name,
                "status": "no_answer",
                "answer": FALLBACK,
                "data": [],
            }

        context = "\n".join(f"[{hit['chunk_id']}] {hit['text']}" for hit in hits)
        prompt = POLICY_PROMPT.format(context=context, question=question)
        answer = self.llm.invoke(prompt).content.strip()
        return {
            "from": self.name,
            "status": "answered",
            "answer": answer,
            "data": [hit["chunk_id"] for hit in hits],
        }


class ActionAgent:
    name = "action"

    def __init__(self, llm, desk):
        self.llm = llm
        self.desk = desk
        self.tools = make_tools(desk)

    def handle(self, message):
        out = run_tool(self.tools, message["task"], message["payload"])
        if not out["ok"]:
            return {
                "from": self.name,
                "status": "failed",
                "answer": f"Request failed: {out['error']}",
                "data": None,
            }

        result = out["result"]
        prompt = NOTE_PROMPT.format(task=message["task"], result=result)
        answer = self.llm.invoke(prompt).content.strip()
        return {
            "from": self.name,
            "status": result.get("status", "done"),
            "answer": answer,
            "data": result,
        }


class Coordinator:
    def __init__(self, policy_agent, action_agent):
        self.policy_agent = policy_agent
        self.action_agent = action_agent
        self.log = []

    def process(self, text):
        req = parse_request(text)
        missing = missing_fields(req)
        if missing:
            return {
                "request": text,
                "agent": None,
                "status": "invalid",
                "answer": "Missing: " + ", ".join(missing),
            }

        intent = req["intent"]
        if intent == "policy":
            msg = make_message(
                "coordinator",
                "policy",
                "answer_policy",
                {"employee_id": req["employee_id"], "question": req["question"]},
            )
            reply = self.policy_agent.handle(msg)
        elif intent == "apply":
            msg = make_message(
                "coordinator",
                "action",
                "apply_leave",
                {
                    "employee_id": req["employee_id"],
                    "leave_type": req["leave_type"],
                    "days": req["days"],
                },
            )
            reply = self.action_agent.handle(msg)
        else:
            msg = make_message(
                "coordinator",
                "action",
                "check_balance",
                {
                    "employee_id": req["employee_id"],
                    "leave_type": req["leave_type"],
                },
            )
            reply = self.action_agent.handle(msg)

        self.log.append(msg)
        self.log.append(reply)
        return {
            "request": text,
            "agent": msg["to"],
            "status": reply["status"],
            "answer": reply["answer"],
        }


def summarize(results):
    counts = {}
    for item in results:
        status = item["status"]
        counts[status] = counts.get(status, 0) + 1
    return dict(sorted(counts.items()))



-------------------------knowledge.py-------------------------------------------------------------
import math
import re
from config import (
    COMPARTMENT_ID,
    EMBED_MODEL_ID,
    ENDPOINT,
    MIN_SCORE,
    MODEL_ID,
    SOURCE,
    TOP_K,
)


def _make_client():
    import oci

    return oci.generative_ai_inference.GenerativeAiInferenceClient(
        oci.config.from_file(),
        service_endpoint=ENDPOINT,
        retry_strategy=oci.retry.DEFAULT_RETRY_STRATEGY,
        timeout=(10, 120),
    )


def make_llm(temperature=0.0, max_tokens=200):
    from langchain_oci import ChatOCIGenAI

    client = _make_client()
    return ChatOCIGenAI(
        model_id=MODEL_ID,
        service_endpoint=ENDPOINT,
        compartment_id=COMPARTMENT_ID,
        client=client,
        model_kwargs={"temperature": temperature, "max_tokens": max_tokens},
    )


def make_embedder():
    from langchain_oci import OCIGenAIEmbeddings

    client = _make_client()
    return OCIGenAIEmbeddings(
        model_id=EMBED_MODEL_ID,
        service_endpoint=ENDPOINT,
        compartment_id=COMPARTMENT_ID,
        client=client,
    )


def chunk_policy(text, source=SOURCE):
    blocks = re.split(r"\n\s*\n", text.strip())
    chunks = []
    for block in blocks:
        cleaned = " ".join(line.strip() for line in block.splitlines() if line.strip())
        if not cleaned:
            continue
        topic = cleaned.split(":", 1)[0].strip() if ":" in cleaned else ""
        chunks.append(
            {
                "chunk_id": f"pol-{len(chunks) + 1:02d}",
                "text": cleaned,
                "metadata": {"source": source, "topic": topic},
            }
        )
    return chunks


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def build_index(chunks, embedder):
    if not chunks:
        return []
    vectors = embedder.embed_documents([c["text"] for c in chunks])
    return [{**chunk, "vector": vec} for chunk, vec in zip(chunks, vectors)]


def retrieve(index, question, embedder, k=TOP_K, min_score=MIN_SCORE):
    q_vec = embedder.embed_query(question)
    hits = []
    for record in index:
        score = round(cosine(record["vector"], q_vec), 4)
        if score >= min_score:
            hits.append(
                {
                    "chunk_id": record["chunk_id"],
                    "text": record["text"],
                    "score": score,
                }
            )
    hits.sort(key=lambda item: item["score"], reverse=True)
    return hits[:k]
-------------------------main.py-------------------------------------------------------------
import sys
from agents import ActionAgent, Coordinator, PolicyAgent, summarize
from config import POLICY_TEXT, REQUESTS
from knowledge import build_index, chunk_policy, make_embedder, make_llm
from tools import LeaveDesk


def _print_result(result):
    print()
    print(f"Request: {result['request']}")
    print(f"[{result['agent']}] {result['status']}")
    print(f"Answer: {result['answer']}")


if __name__ == "__main__":
    if "--check" in sys.argv:
        llm = make_llm()
        reply = llm.invoke("Reply with exactly: OCI Generative AI is working.")
        print(reply.content.strip())
        embedder = make_embedder()
        print("Embedding size:", len(embedder.embed_query("hello")))
        sys.exit(0)

    embedder = make_embedder()
    index = build_index(chunk_policy(POLICY_TEXT), embedder)
    print("Indexed chunks:", len(index))

    llm = make_llm()
    desk = LeaveDesk()
    coordinator = Coordinator(
        PolicyAgent(llm, embedder, index),
        ActionAgent(llm, desk),
    )

    if "--interactive" in sys.argv:
        while True:
            text = input("Leave request (or exit): ").strip()
            if not text or text.lower() in {"exit", "quit"}:
                break
            _print_result(coordinator.process(text))
    else:
        results = []
        for req in REQUESTS:
            res = coordinator.process(req)
            results.append(res)
            _print_result(res)

        print()
        print("Summary:", summarize(results))
        print("Leaves:", desk.leaves)
        print("A2A messages:", len(coordinator.log))
-------------------------tool.py-------------------------------------------------------------
import copy
import re
from config import EMPLOYEES, FIRST_LEAVE_ID, LEAVE_TYPES, MAX_CASUAL_AT_ONCE


def parse_request(text):
    emp_match = re.search(r"\b(E\d{3})\b", text)
    employee_id = emp_match.group(1) if emp_match else None

    type_match = re.search(r"\b(casual|sick|earned)\b", text, re.IGNORECASE)
    leave_type = type_match.group(1).lower() if type_match else None

    days_match = re.search(r"\b(\d+)\s*days?\b", text, re.IGNORECASE)
    days = int(days_match.group(1)) if days_match else None

    lower = text.lower()
    if "apply" in lower:
        intent = "apply"
    elif "balance" in lower:
        intent = "balance"
    else:
        intent = "policy"

    question = re.sub(r"^\s*E\d{3}\s*:\s*", "", text).strip()

    return {
        "employee_id": employee_id,
        "intent": intent,
        "leave_type": leave_type,
        "days": days,
        "question": question,
    }


def missing_fields(request):
    needed = ["employee_id"]
    if request.get("intent") == "balance":
        needed.append("leave_type")
    elif request.get("intent") == "apply":
        needed.extend(["leave_type", "days"])
    return [field for field in needed if request.get(field) is None]


class LeaveDesk:
    def __init__(self, employees=None):
        self.employees = copy.deepcopy(EMPLOYEES if employees is None else employees)
        self.leaves = []
        self.next_leave_id = FIRST_LEAVE_ID

    def _validate(self, employee_id, leave_type):
        if employee_id not in self.employees:
            raise ValueError(f"Unknown employee: {employee_id}")
        if leave_type not in LEAVE_TYPES:
            raise ValueError(f"Unknown leave type: {leave_type}")

    def _balance_map(self, employee_id):
        emp = self.employees[employee_id]
        if isinstance(emp.get("balance"), dict):
            return emp["balance"]
        if isinstance(emp.get("balances"), dict):
            return emp["balances"]
        return emp

    def check_balance(self, employee_id, leave_type):
        self._validate(employee_id, leave_type)
        balance = self._balance_map(employee_id)[leave_type]
        return {
            "employee_id": employee_id,
            "leave_type": leave_type,
            "balance": balance,
        }

    def apply_leave(self, employee_id, leave_type, days):
        self._validate(employee_id, leave_type)
        if days < 1:
            raise ValueError("Days must be at least 1")
        if leave_type == "casual" and days > MAX_CASUAL_AT_ONCE:
            raise ValueError(
                f"Casual leave is limited to {MAX_CASUAL_AT_ONCE} days at a time"
            )

        balances = self._balance_map(employee_id)
        current_balance = balances[leave_type]
        if days > current_balance:
            return {
                "status": "rejected",
                "reason": "insufficient balance",
                "employee_id": employee_id,
                "leave_type": leave_type,
                "requested": days,
                "balance": current_balance,
            }

        balances[leave_type] = current_balance - days
        record = {
            "status": "approved",
            "leave_id": f"LV-{self.next_leave_id}",
            "employee_id": employee_id,
            "name": self.employees[employee_id]["name"],
            "leave_type": leave_type,
            "days": days,
            "balance_left": balances[leave_type],
        }
        self.next_leave_id += 1
        self.leaves.append(record)
        return record


def make_tools(desk):
    return {
        "check_balance": desk.check_balance,
        "apply_leave": desk.apply_leave,
    }


def run_tool(tools, name, args):
    if name not in tools:
        return {"ok": False, "error": f"unknown tool: {name}"}
    try:
        return {"ok": True, "result": tools[name](**args)}
    except (ValueError, TypeError) as exc:
        return {"ok": False, "error": str(exc)}
