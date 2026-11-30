LeaveDesk: A Two-Agent HR Leave Request Processor with RAG and Tools on OCI Generative AI
Objective
LeaveDesk processes employees' HR leave requests one by one. A coordinator reads each request and sends it, as an A2A-style message, to one of two agents: the policy agent answers leave-policy questions from the HR policy (RAG), and the action agent checks balances and applies leave (tools). Both agents use OCI Generative AI.
Each request is handled on its own (no chat history). The program runs a batch of requests, or reads requests typed in the terminal.
Folder Structure
Project/
|-- main.py
|-- config.py
|-- knowledge.py
|-- tools.py
|-- agents.py
|-- setup_oci.sh
|-- installation.txt
main.py: runs the demo; write it last.
config.py: given settings and data (do not change).
knowledge.py: OCI Generative AI models and RAG over the leave policy.
tools.py: request parsing, the leave tools and the tool runner.
agents.py: the A2A message, the policy and action agents, and the coordinator.
setup_oci.sh: one-time OCI setup (do not edit).
installation.txt: the required libraries.
Step 1: Set up OCI and the libraries (once)
cd Project
sh setup_oci.sh
pip install -r installation.txt
Step 2: Understand the given data in config.py
ENDPOINT, COMPARTMENT_ID, MODEL_ID, EMBED_MODEL_ID: OCI Generative AI settings.
SOURCE, POLICY_TEXT: the HR leave policy, one "Topic: details" paragraph per topic. TOP_K (2), MIN_SCORE (0.35).
LEAVE_TYPES (casual, sick, earned), MAX_CASUAL_AT_ONCE (3), EMPLOYEES (id → name and balance per leave type), FIRST_LEAVE_ID (2001).
REQUESTS: the six demo requests. FALLBACK, POLICY_PROMPT (with {context}, {question}) and NOTE_PROMPT (with {task}, {result}).
Step 3: Write the code, file by file
1. knowledge.py: make_llm(temperature=0.0, max_tokens=200) and make_embedder()
Create one client with oci.generative_ai_inference.GenerativeAiInferenceClient(oci.config.from_file(), service_endpoint=ENDPOINT, retry_strategy=oci.retry.DEFAULT_RETRY_STRATEGY, timeout=(10, 120)). Import oci and langchain_oci inside the functions.
make_llm returns ChatOCIGenAI(model_id=MODEL_ID, service_endpoint=ENDPOINT, compartment_id=COMPARTMENT_ID, client=client, model_kwargs={"temperature": temperature, "max_tokens": max_tokens}).
make_embedder returns OCIGenAIEmbeddings(model_id=EMBED_MODEL_ID, service_endpoint=ENDPOINT, compartment_id=COMPARTMENT_ID, client=client).
2. knowledge.py: chunk_policy(text, source=SOURCE), cosine(a, b) and build_index(chunks, embedder)
chunk_policy: split on blank lines (skip empty blocks), join each block's stripped lines with one space and return [{"chunk_id": "pol-01", "text", "metadata": {"source": source, "topic": text before the first ":"}}, ...].
cosine: dot product divided by the product of the lengths; 0.0 if either length is zero.
build_index: embed all chunk texts with ONE embed_documents call and return copies of the chunks with an extra "vector" key.
3. knowledge.py: retrieve(index, question, embedder, k=TOP_K, min_score=MIN_SCORE)
Score every record against embed_query(question) with cosine rounded to 4 decimals, as {"chunk_id", "text", "score"}.
Keep hits whose rounded score is >= min_score, sort highest first and return the first k.
4. tools.py: parse_request(text)
employee_id: an id like E101 (E + 3 digits), else None. leave_type: casual, sick or earned in any case, stored lowercase, else None. days: the number before "day"/"days" as int, else None.
intent: "apply" if the lowercase text contains "apply", else "balance" if it contains "balance", else "policy". question: the text without a leading "E101:" prefix, stripped.
Return {"employee_id", "intent", "leave_type", "days", "question"}.
5. tools.py: missing_fields(request)
Needed fields: employee_id always; plus leave_type for "balance"; plus leave_type and days for "apply".
Return the needed fields whose value is None, in that order.
6. tools.py: class LeaveDesk(employees=None)
self.employees is a deep copy of EMPLOYEES (or of employees), self.leaves is a list, and leave numbers start at FIRST_LEAVE_ID.
Both methods first raise ValueError("Unknown employee: E205") or ValueError("Unknown leave type: annual").
check_balance(employee_id, leave_type) → {"employee_id", "leave_type", "balance"}.
apply_leave(employee_id, leave_type, days): ValueError("Days must be at least 1") if days < 1; ValueError("Casual leave is limited to 3 days at a time") for casual leave above MAX_CASUAL_AT_ONCE. If days > balance return {"status": "rejected", "reason": "insufficient balance", "employee_id", "leave_type", "requested", "balance"}.
Otherwise reduce the balance, build {"status": "approved", "leave_id": "LV-2001", "employee_id", "name", "leave_type", "days", "balance_left"}, increase the leave number, append it to self.leaves and return it.
7. tools.py: make_tools(desk) and run_tool(tools, name, args)
make_tools returns {"check_balance", "apply_leave"} mapped to the desk methods.
run_tool: unknown name → {"ok": False, "error": "unknown tool: <name>"}; success → {"ok": True, "result": tools[name](**args)}; a ValueError or TypeError → {"ok": False, "error": the error message}.
8. agents.py: make_message(sender, receiver, task, payload) and class PolicyAgent(llm, embedder, index)
make_message returns the A2A message {"from": sender, "to": receiver, "task": task, "payload": a copy of payload}.
PolicyAgent has name = "policy". handle(message) retrieves hits for payload["question"]. With no hits return {"from": "policy", "status": "no_answer", "answer": FALLBACK, "data": []} without calling the model.
Otherwise fill POLICY_PROMPT with context ("[pol-04] text" lines joined with newlines) and the question, and return {"from": "policy", "status": "answered", "answer": the stripped reply content, "data": the chunk ids}.
9. agents.py: class ActionAgent(llm, desk)
name = "action"; keep self.llm, self.desk and self.tools = make_tools(desk).
handle(message): out = run_tool(self.tools, message["task"], message["payload"]). If it fails return {"from": "action", "status": "failed", "answer": "Request failed: <error>", "data": None} without calling the model.
Otherwise answer = the stripped reply content of llm.invoke(NOTE_PROMPT filled with the task and the result), and return {"from": "action", "status": the result's "status" (or "done" if it has none), "answer", "data": the result}.
10. agents.py: class Coordinator(policy_agent, action_agent) and summarize(results)
Keep both agents and self.log, an empty list of A2A messages and replies.
process(text): parse the request. If fields are missing return {"request": text, "agent": None, "status": "invalid", "answer": "Missing: " + the missing fields joined with ", "} and send nothing.
"policy" intent → message("coordinator", "policy", "answer_policy", {"employee_id", "question"}) to the policy agent. "apply" → task "apply_leave" with {"employee_id", "leave_type", "days"}; "balance" → task "check_balance" with {"employee_id", "leave_type"}, to the action agent.
Append the message and the reply to self.log, and return {"request": text, "agent": message["to"], "status": reply["status"], "answer": reply["answer"]}.
summarize(results): count the results by status and return the counts as a dict sorted by status.
Step 4: Write the main program
python3 main.py --check: print the reply content of make_llm() for "Reply with exactly: OCI Generative AI is working.", then "Embedding size:" and len(make_embedder().embed_query("hello")) (1536), and stop.
python3 main.py: index = build_index(chunk_policy(POLICY_TEXT), make_embedder()); print "Indexed chunks:" and its length. Create desk = LeaveDesk() and coordinator = Coordinator(PolicyAgent(make_llm(), embedder, index), ActionAgent(llm, desk)).
Process every request in REQUESTS. For each result print a blank line, "Request: <request>", f"[{agent}] {status}" and "Answer: <answer>".
Then print a blank line, "Summary:" with summarize(results), "Leaves:" with desk.leaves and "A2A messages:" with len(coordinator.log).
python3 main.py --interactive: after building the coordinator, repeatedly read a request with input("Leave request (or exit): "), stop on an empty line, exit or quit, and print each result in the same three-line format. (Not checked by the test cases.)
A test case runs python3 main.py with stand-in models in place of make_llm() and make_embedder() (no OCI calls) and checks the printed lines, so import them from knowledge, call them inside the __main__ block and print exactly as in the Sample Output.
Sample Output
Indexed chunks: 6
Request: E101: How many earned leave days can I carry forward?
[policy] answered
Answer: You can carry forward up to 5 unused earned leave days to the next year [pol-04].
Request: E101: Please apply 2 days casual leave
[action] approved
Answer: Your casual leave for 2 days has been approved, Priya (Leave ID: LV-2001), and you have 2 days remaining.
Request: E102: Check my sick leave balance
[action] done
Answer: Employee E102 has a remaining sick leave balance of 2 days.
Request: E102: Apply 4 days sick leave
[action] rejected
Answer: Your sick leave request for 4 days has been rejected due to insufficient leave balance (current balance: 2 days).
Request: E205: Apply 1 day earned leave
[action] failed
Answer: Request failed: Unknown employee: E205
Request: Apply 2 days casual leave
[None] invalid
Answer: Missing: employee_id
Summary: {'answered': 1, 'approved': 1, 'done': 1, 'failed': 1, 'invalid': 1, 'rejected': 1}
Leaves: [{'status': 'approved', 'leave_id': 'LV-2001', 'employee_id': 'E101', 'name': 'Priya', 'leave_type': 'casual', 'days': 2, 'balance_left': 2}]
A2A messages: 10
Note:

Use exactly the names, parameters and messages given above, and write each function in the file named in its heading.
Import settings from config.py and functions from the other files (for example from config import MIN_SCORE). Put the demo code under if __name__ == "__main__":.
The model's wording may differ; the agents, statuses, leaves and message count should match.
When you finish, run rm -rf ~/.oci.
Execution Instructions
To run and check test case status:
Click the Run Test Case button on the interface.
To run from the terminal:
Navigate to the project directory:
cd Project
Install the required dependencies:
pip install -r installation.txt
To execute the main program:
python3 main.py
