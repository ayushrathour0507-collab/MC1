Q1.
QuickRide Rentals: A Car Rental Concierge Agent with RAG, Tools and Memory on OCI Generative AI



Objective
QuickRide Rentals needs a concierge assistant that answers policy questions from its rental guide (RAG), checks car availability, quotes rental prices and books vehicles (tools called by an agent), and remembers what the customer said earlier (memory). The agent writes its replies with OCI Generative AI.

The test cases use a stand-in embedder and model. Once they pass, run the program for real against OCI Generative AI.



Folder Structure
Project/

|-- main.py

|-- config.py

|-- oci_genai.py

|-- knowledge.py

|-- tools.py

|-- memory.py

|-- agent.py

|-- setup_oci.sh

|-- installation.txt



main.py: runs the demo; write it last.

config.py: given settings and data (do not change).

oci_genai.py: chat model and embedding model.

knowledge.py: RAG: chunking, indexing and retrieval.

tools.py: rental desk tools and the tool runner.

memory.py: recent messages and customer facts.

agent.py: plans each turn and writes the reply.

setup_oci.sh: one-time OCI setup (do not edit).

installation.txt: the required libraries.



Step 1: Set up OCI and the libraries (once)
cd Project

sh setup_oci.sh

pip install -r installation.txt



Step 2: Understand the given data in config.py
ENDPOINT, COMPARTMENT_ID, MODEL_ID, EMBED_MODEL_ID: OCI Generative AI settings.

SOURCE, GUIDE_TEXT: the rental guide, one "Topic: details" paragraph per topic.

FLEET (rate, free, max_passengers per car type), TAX_RATE (0.18), FIRST_BOOKING_ID (1101).

TOP_K (2), MIN_SCORE (0.35), MEMORY_WINDOW (4), CONVERSATION (the five demo messages).

FALLBACK, ASK_TEMPLATE (with {missing}) and ANSWER_PROMPT (with {facts}, {history}, {context}, {message}).



Step 3: Write the code, file by file
knowledge.py: chunk_guide(text, source=SOURCE)

Split on blank lines (skip empty blocks) and join each block's stripped lines with one space.
Return [{"chunk_id": "guide-01", "text", "metadata": {"source": source, "topic": text before the first ":"}}, ...], numbered from 01.
knowledge.py: cosine(a, b) and build_index(chunks, embedder)

cosine: dot product divided by the product of the lengths; 0.0 if either length is zero.
build_index: embed all chunk texts with ONE embed_documents call and return copies of the chunks with an extra "vector" key.
knowledge.py: retrieve(index, question, embedder, k=TOP_K, min_score=MIN_SCORE)

Score every record against embed_query(question) with cosine rounded to 4 decimals, as {"chunk_id", "text", "score"}.
Keep hits whose rounded score is >= min_score, sort highest first and return the first k.
tools.py: class RentalDesk(fleet=None)

self.fleet is a deep copy of FLEET (or of fleet), self.bookings is a list, and booking numbers start at FIRST_BOOKING_ID.
Every method raises ValueError("Unknown car type: van") for an unknown car type.
check_availability(car_type) → {"car_type", "available": free > 0, "free_cars"}.
quote_rental(car_type, days, passengers=1): ValueError("Days must be at least 1") if days < 1; ValueError("Too many passengers for hatchback (max 4)") if passengers > max_passengers. subtotal = rate × days, tax = round(subtotal × TAX_RATE), total = subtotal + tax. Return {"car_type", "days", "passengers", "subtotal", "tax", "total"}.
book_car(car_type, days, customer_name, passengers=1): quote first (same errors). No free car → {"status": "unavailable", "car_type"}. Otherwise build {"status": "confirmed", "booking_id": "QR-1101", "customer_name", "car_type", "days", "passengers", "total"}, increase the booking number, reduce the free cars by 1, append it to self.bookings and return it.
tools.py: make_tools(desk) and run_tool(tools, name, args)

make_tools returns {"check_availability", "quote_rental", "book_car"} mapped to the desk methods.
run_tool: unknown name → {"ok": False, "error": "unknown tool: <name>"}; success → {"ok": True, "result": tools[name](**args)}; a ValueError or TypeError → {"ok": False, "error": the error message}.
memory.py: extract_facts(text)

Find name ("my name is" / "My name is" + a capitalised word), car_type (hatchback, sedan or suv in any case, stored lowercase), days (number before "day"/"days") and passengers (number before "passengers", "people" or "adults"), both as int.
Return only the facts found, in that order ({} if none).
memory.py: class ConversationMemory(window=MEMORY_WINDOW)

Attributes self.window, self.messages (list of {"role", "text"}) and self.facts (dict).
add(role, text) appends the message and, only for role "customer", updates facts with extract_facts(text).
recent() returns the last window messages; history_text() joins them as "role: text" lines with newlines ("none" if empty).
facts_text() returns "key=value" pairs sorted by key and joined with "; " ("none" if empty); clear() empties messages and facts.
agent.py: plan(message, facts)

In the lowercase message: "book" → book_car; else "available"/"availability" → check_availability; else "price", "cost", "quote" or "how much" → quote_rental; else return {"action": "rag"}.
Required facts: check_availability → car_type; quote_rental → car_type, days; book_car → car_type, days, name. If any are missing return {"action": "ask", "missing": [missing keys in that order]}.
Otherwise return {"action", "args"}: {"car_type"} for availability; {"car_type", "days", "passengers" (default 1)} for a quote; the quote args plus "customer_name" for a booking.
agent.py: class RentalAgent(llm, embedder, index, desk, memory=None)

Store self.llm, self.embedder, self.index, self.desk, self.memory (new ConversationMemory() if None) and self.tools = make_tools(desk).
handle(message): take history = memory.history_text() before adding the message, then memory.add("customer", message) and plan(message, memory.facts).
"ask" → answer ASK_TEMPLATE (missing joined with " and "), route "ask". "rag" with no hits from retrieve → answer FALLBACK, route "rag". These two do not call the model.
RAG hits → context is "[guide-03] text" lines joined with newlines, sources = chunk ids, route "rag". Tool action → context is "Tool <action> returned: <run_tool result>", route "tool", tool = the action.
Then answer = llm.invoke(ANSWER_PROMPT filled with memory.facts_text(), history, context, message).content.strip().
Always add the answer as role "assistant" and return {"route", "answer", "sources" ([] unless RAG hits), "tool" (None unless a tool route)}.
oci_genai.py: make_llm(temperature=0.0, max_tokens=200) and make_embedder()

Create one client with oci.generative_ai_inference.GenerativeAiInferenceClient(oci.config.from_file(), service_endpoint=ENDPOINT, retry_strategy=oci.retry.DEFAULT_RETRY_STRATEGY, timeout=(10, 120)). Import oci and langchain_oci inside the functions.
make_llm returns ChatOCIGenAI(model_id=MODEL_ID, service_endpoint=ENDPOINT, compartment_id=COMPARTMENT_ID, client=client, model_kwargs={"temperature": temperature, "max_tokens": max_tokens}).
make_embedder returns OCIGenAIEmbeddings(model_id=EMBED_MODEL_ID, service_endpoint=ENDPOINT, compartment_id=COMPARTMENT_ID, client=client).


Step 4: Write the main program

python3 main.py --check: print the reply content of make_llm() for "Reply with exactly: OCI Generative AI is working.", then "Embedding size:" and len(make_embedder().embed_query("hello")) (1536), and stop.



python3 main.py: index = build_index(chunk_guide(GUIDE_TEXT), make_embedder()); print "Indexed chunks:" and its length.



Create desk = RentalDesk() and agent = RentalAgent(make_llm(), embedder, index, desk).



For each message in CONVERSATION: reply = agent.handle(message), then print a blank line, "Customer: <message>", f"[{route}] tool={tool} sources={sources}" and "QuickRide: <answer>".



Finally print a blank line, then "Facts:" agent.memory.facts, "Bookings:" desk.bookings and "Sedans left:" with the free sedans.



A test case runs python3 main.py with stand-in models in place of make_llm() and make_embedder() (no OCI calls) and checks the printed lines, so import them from oci_genai, call them inside the __main__ block and print exactly as in the Sample Output.



Sample Output


Indexed chunks: 6



Customer: Hi, my name is Vikram. What is the pickup timing?

[rag] tool=None sources=['guide-01']

QuickRide: Hello Vikram, vehicles can be picked up from 7 AM to 9 PM daily with a valid driving licence and government photo ID.



Customer: Is a sedan available?

[tool] tool=check_availability sources=[]

QuickRide: Yes, Vikram, a sedan is currently available with 2 cars free.



Customer: How much would it cost for 3 days for 4 passengers?

[tool] tool=quote_rental sources=[]

QuickRide: The total cost for a sedan for 3 days for 4 passengers is 7,788 rupees, including taxes.



Customer: Great, please book it.

[tool] tool=book_car sources=[]

QuickRide: Your booking is confirmed, Vikram. Your booking ID is QR-1101, and the total cost is 7,788 rupees.



Customer: What is the fuel policy?

[rag] tool=None sources=['guide-03']

QuickRide: Cars are handed over with a full tank and must be returned full; missing fuel is billed at pump rates plus 200 rupees.



Facts: {'name': 'Vikram', 'car_type': 'sedan', 'days': 3, 'passengers': 4}

Bookings: [{'status': 'confirmed', 'booking_id': 'QR-1101', 'customer_name': 'Vikram', 'car_type': 'sedan', 'days': 3, 'passengers': 4, 'total': 7788}]

Sedans left: 1



Note:
Use exactly the names, parameters and messages given above, and write each function in the file named in its heading.
Import settings from config.py and functions from the other files (for example from config import TOP_K). Put the demo code under if __name__ == "__main__":.
The model's wording and the real scores may differ; the routes, tools, facts and bookings should match.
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
