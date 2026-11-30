MotoMend: A Two-Agent Two-Wheeler Service Desk with Express Fallback, RAG and Tools on OCI Generative AI
Objective
MotoMend is a two-wheeler service centre. Riders send requests such as "Does the warranty cover the battery?", "What is my job status?" or "Book an express service on Saturday". A coordinator parses each request and sends it as an A2A-style message to one of two agents: the policy agent answers from the service policy (RAG), and the workshop agent checks job status and books services (tools). When an express slot is full, the coordinator automatically sends a second message to book a standard service on the same day. Both agents use OCI Generative AI.
Each request is handled on its own (no chat history). The program runs a list of requests, or reads requests typed in the terminal.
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
knowledge.py: OCI Generative AI models and RAG over the service policy.
tools.py: request parsing, the workshop tools and the tool runner.
agents.py: the A2A message, the policy and workshop agents, and the coordinator with the express fallback.
setup_oci.sh: one-time OCI setup (do not edit).
installation.txt: the required libraries.
Step 1: Set up OCI and the libraries (once)
cd Project
sh setup_oci.sh
pip install -r installation.txt
Step 2: Understand the given data in config.py
ENDPOINT, COMPARTMENT_ID, MODEL_ID, EMBED_MODEL_ID: OCI Generative AI settings.
SOURCE, POLICY_TEXT: the service policy, one "Topic: details" paragraph per topic. TOP_K (2), MIN_SCORE (0.35).
SERVICES (standard, express), PRICES (799 and 1299 rupees), SLOTS (service → day → free slots), VEHICLES (vehicle number → owner, model, job) and FIRST_BOOKING_ID (501).
REQUESTS: the seven demo requests. FALLBACK, POLICY_PROMPT (with {context}, {question}) and NOTE_PROMPT (with {task}, {result}).
Step 3: Write the code, file by file
1. knowledge.py: make_llm(temperature=0.0, max_tokens=200) and make_embedder()
Create one client with oci.generative_ai_inference.GenerativeAiInferenceClient(oci.config.from_file(), service_endpoint=ENDPOINT, retry_strategy=oci.retry.DEFAULT_RETRY_STRATEGY, timeout=(10, 120)). Import oci and langchain_oci inside the functions.
make_llm returns ChatOCIGenAI(model_id=MODEL_ID, service_endpoint=ENDPOINT, compartment_id=COMPARTMENT_ID, client=client, model_kwargs={"temperature": temperature, "max_tokens": max_tokens}).
make_embedder returns OCIGenAIEmbeddings(model_id=EMBED_MODEL_ID, service_endpoint=ENDPOINT, compartment_id=COMPARTMENT_ID, client=client).
2. knowledge.py: chunk_policy(text, source=SOURCE), cosine(a, b) and build_index(chunks, embedder)
chunk_policy: split on blank lines (skip empty blocks), join each block's stripped lines with one space and return [{"chunk_id": "policy-01", "text", "metadata": {"source": source, "topic": text before the first ":"}}, ...].
cosine: dot product divided by the product of the lengths; 0.0 if either length is zero.
build_index: embed all chunk texts with ONE embed_documents call and return copies of the chunks with an extra "vector" key.
3. knowledge.py: retrieve(index, question, embedder, k=TOP_K, min_score=MIN_SCORE)
Score every record against embed_query(question) with cosine rounded to 4 decimals, as {"chunk_id", "text", "score"}.
Keep hits whose rounded score is >= min_score, sort highest first and return the first k.
4. tools.py: parse_request(text) and missing_fields(request)
vehicle_id: a number like KA01AB1234 (2 capital letters, 2 digits, 2 capital letters, 4 digits; capitals only), else None. day: monday to sunday in any case, stored lowercase, else None.
intent: "book" if the lowercase text contains "book", else "status" if it contains "status", else "policy". service: "express" if the lowercase text contains "express", else "standard". question: the text without a leading "KA01AB1234:" prefix, stripped.
Return {"vehicle_id", "intent", "service", "day", "question"}.
missing_fields: needed fields are vehicle_id always, plus day for "book". Return the needed fields whose value is None, in that order.
5. tools.py: class WorkshopDesk(slots=None, vehicles=None)
self.slots and self.vehicles are deep copies of SLOTS and VEHICLES (or of the values passed in), self.bookings is a list, and booking numbers start at FIRST_BOOKING_ID.
Both methods raise ValueError("Unknown vehicle: TN09ZZ0001") for an unknown vehicle.
job_status(vehicle_id) → {"vehicle_id", "owner", "model", "job"}.
book_service(vehicle_id, day, service="standard"): ValueError("Unknown service: deluxe") for a service not in SERVICES. If that service has no free slot on that day (missing day or 0) return {"status": "unavailable", "service", "day"}.
Otherwise take 1 from the free slots, build {"status": "booked", "booking_id": "MM-501", "vehicle_id", "owner", "service", "day", "price": PRICES[service]}, increase the booking number, append it to self.bookings and return it.
6. tools.py: make_tools(desk) and run_tool(tools, name, args)
make_tools returns {"job_status", "book_service"} mapped to the desk methods.
run_tool: unknown name → {"ok": False, "error": "unknown tool: <name>"}; success → {"ok": True, "result": tools[name](**args)}; a ValueError or TypeError → {"ok": False, "error": the error message}.
7. agents.py: make_message(sender, receiver, task, payload) and class PolicyAgent(llm, embedder, index)
make_message returns the A2A message {"from": sender, "to": receiver, "task": task, "payload": a copy of payload}.
PolicyAgent has name = "policy". handle(message) retrieves hits for payload["question"]. With no hits return {"from": "policy", "status": "no_answer", "answer": FALLBACK, "data": []} without calling the model.
Otherwise fill POLICY_PROMPT with context ("[policy-01] text" lines joined with newlines) and the question, and return {"from": "policy", "status": "answered", "answer": the stripped reply content, "data": the chunk ids}.
8. agents.py: class WorkshopAgent(llm, desk)
name = "workshop"; keep self.llm, self.desk and self.tools = make_tools(desk).
handle(message): out = run_tool(self.tools, message["task"], message["payload"]). If it fails return {"from": "workshop", "status": "failed", "answer": "Request failed: <error>", "data": None}.
If the result's status is "unavailable" return {"from": "workshop", "status": "unavailable", "answer": f"No {service} slot on {day}.", "data": the result}. In both cases do not call the model.
Otherwise answer = the stripped reply content of llm.invoke(NOTE_PROMPT filled with the task and the result), and return {"from": "workshop", "status": the result's "status" (or "done" if it has none), "answer", "data": the result}.
9. agents.py: class Coordinator(policy_agent, workshop_agent): routing and the message log
Keep both agents and self.log, an empty list. Every message sent and every reply received is appended to self.log (message first, then reply).
process(text) returns {"request": text, "agent", "status", "service", "answer"}. If fields are missing return {"request", "agent": None, "status": "invalid", "service": None, "answer": "Missing: " + the missing fields joined with ", "} and send nothing.
"policy" → message("coordinator", "policy", "answer_policy", {"vehicle_id", "question"}) to the policy agent. "status" → message("coordinator", "workshop", "job_status", {"vehicle_id"}) to the workshop agent. For both, "service" is None, and "agent", "status" and "answer" come from the message's "to" and the reply.
10. agents.py: Coordinator book requests with the express fallback, and summarize(results)
"book" → message("coordinator", "workshop", "book_service", {"vehicle_id", "day", "service"}) to the workshop agent.
If the reply is "unavailable" and the service was "express", send a second book_service message with the same vehicle and day and service "standard", and use that reply instead.
Return {"request", "agent": "workshop", "status": the final reply status, "service": the service of the last message sent, "answer": the final reply answer}.
summarize(results): count the results by status and return the counts as a dict sorted by status.
Step 4: Write the main program
python3 main.py --check: print the reply content of make_llm() for "Reply with exactly: OCI Generative AI is working.", then "Embedding size:" and len(make_embedder().embed_query("hello")) (1536), and stop.
python3 main.py: index = build_index(chunk_policy(POLICY_TEXT), make_embedder()); print "Indexed chunks:" and its length. Create desk = WorkshopDesk() and coordinator = Coordinator(PolicyAgent(make_llm(), embedder, index), WorkshopAgent(llm, desk)).
results = [coordinator.process(text) for text in REQUESTS], in order. For each result print a blank line, "Request: <request>", f"[{agent}] {status} (service: {service})" and "Answer: <answer>".
Then print a blank line, "Summary:" with summarize(results), "Bookings:" with desk.bookings, "Express slots left:" with desk.slots["express"] and "A2A messages:" with len(coordinator.log).
python3 main.py --interactive: after building the coordinator, repeatedly read a request with input("Service request (or exit): "), stop on an empty line, exit or quit, and print each result of coordinator.process in the same three-line format. (Not checked by the test cases.)
A test case runs python3 main.py with stand-in models in place of make_llm() and make_embedder() (no OCI calls) and checks the printed lines, so import them from knowledge, call them inside the __main__ block and print exactly as in the Sample Output.
Sample Output
Indexed chunks: 6
Request: KA05MX7788: Does the warranty cover the battery?
[policy] answered (service: None)
Answer: No, the warranty does not cover batteries. [policy-01]
Request: KA01AB1234: Book an express service on Saturday
[workshop] booked (service: express)
Answer: Your express service for vehicle KA01AB1234 is booked for Saturday under booking ID MM-501, costing 1299 rupees.
Request: KA05MX7788: Book an express service on Saturday
[workshop] booked (service: standard)
Answer: Your standard service for vehicle KA05MX7788 is booked for Saturday under booking ID MM-502, costing 799 rupees.
Request: KA01AB1234: What is my job status?
[workshop] done (service: None)
Answer: Your Honda Activa 6G with vehicle ID KA01AB1234 is ready for pickup, Arjun.
Request: KA05MX7788: Book a service on Sunday
[workshop] unavailable (service: standard)
Answer: No standard slot on sunday.
Request: TN09ZZ0001: Book a service on Monday
[workshop] failed (service: standard)
Answer: Request failed: Unknown vehicle: TN09ZZ0001
Request: Book an express service on Monday
[None] invalid (service: None)
Answer: Missing: vehicle_id
Summary: {'answered': 1, 'booked': 2, 'done': 1, 'failed': 1, 'invalid': 1, 'unavailable': 1}
Bookings: [{'status': 'booked', 'booking_id': 'MM-501', 'vehicle_id': 'KA01AB1234', 'owner': 'Arjun', 'service': 'express', 'day': 'saturday', 'price': 1299}, {'status': 'booked', 'booking_id': 'MM-502', 'vehicle_id': 'KA05MX7788', 'owner': 'Divya', 'service': 'standard', 'day': 'saturday', 'price': 799}]
Express slots left: {'saturday': 0, 'sunday': 0}
A2A messages: 14
Note:
Use exactly the names, parameters and messages given above, and write each function in the file named in its heading.
Import settings from config.py and functions from the other files (for example from config import PRICES). Put the demo code under if __name__ == "__main__":.
The model's wording may differ; the order, agents, statuses, services, bookings and message count should match.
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
