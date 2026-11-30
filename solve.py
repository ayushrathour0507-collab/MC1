import re
from pathlib import Path
import oci
from langchain_oci import ChatOCIGenAI

txt = "\n".join(p.read_text() for p in Path(".").glob("*.py") if p.name != "solve.py")
ENDPOINT = re.search(r"https://inference\.generativeai\.[^\s\"']+", txt).group(0)
COMPARTMENT_ID = re.search(r"ocid1\.compartment\.[^\s\"']+", txt).group(0)
MODEL_ID = (re.search(r"(?:cohere|meta)\.(?!embed)[a-zA-Z0-9._-]+", txt) or ["cohere.command-a-03-2025"])[0]

c = oci.generative_ai_inference.GenerativeAiInferenceClient(
    oci.config.from_file(), service_endpoint=ENDPOINT
)
llm = ChatOCIGenAI(
    model_id=MODEL_ID, service_endpoint=ENDPOINT,
    compartment_id=COMPARTMENT_ID, client=c,
    model_kwargs={"temperature": 0.2, "max_tokens": 4000},
)

q = Path("q.txt").read_text() if Path("q.txt").exists() else ""
tst = next(Path("../pytest").glob("test*.py")).read_text()
files = [p.name for p in sorted(Path(".").glob("*.py")) if p.name not in {"config.py", "solve.py", "tests.py"}]

for f in files:
    ctx = "\n\n".join(f"=== {p.name} ===\n{p.read_text()}" for p in sorted(Path(".").glob("*.py")) if p.name != "solve.py")
    p = f"Write ONLY valid Python code for {f} so all tests pass. Use flat imports only (no relative imports). Import oci and langchain_oci inside functions.\n\nQuestion:\n{q}\n\nFiles:\n{ctx}\n\ntests.py:\n{tst}"
    out = llm.invoke(p).content.strip()
    m = re.search(r"```(?:python)?\n(.*?)\n```", out, re.DOTALL)
    Path(f).write_text((m.group(1) if m else out) + "\n")
    print("Wrote", f)
