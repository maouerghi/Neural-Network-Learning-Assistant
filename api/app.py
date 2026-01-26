
# api/app.py
import os
import time
import uuid
import threading
from collections import deque
from pathlib import Path
from typing import Optional, List, Dict, Any

import nbformat
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# If you don't have sse-starlette installed, we will use StreamingResponse directly.
# pip install fastapi uvicorn nbformat

# --- Configure this to your notebook file that defines: Config, SYSTEM_PROMPT,
#     search_system (AdvancedSearch), build_context(...)
NOTEBOOK_PATH = Path("../notebooks/04_RAG.ipynb")  # <-- change to your path/name

# -----------------------------
# Load the .ipynb (include only pipeline cells; skip demo/tests)
# -----------------------------
class IpynbModule:
    def __init__(self, path: Path):
        self.path = path
        self.mtime = 0.0
        self.globals: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def _should_execute_cell(self, source: str) -> bool:
        keep_markers = [
            "import ", "from ",
            "class Config",
            "SYSTEM_PROMPT", "def build_user_prompt",
            "class SearchCache", "class AdvancedSearch",
            "embedding_model = SentenceTransformer(",
            "chromadb.PersistentClient(",
            "collection = chroma_client.get_collection(",
            "search_cache = SearchCache(",
            "search_system = AdvancedSearch(",
            "def build_context(",
            # We will NOT rely on notebook's answer(); we’ll build a history-aware one here
            # "def answer(",
        ]
        skip_markers = [
            "print_response(", "🧪 TEST",
            "result1 = answer(", "result2 = answer(", "result3 = answer(", "result4 = answer(", "result5 = answer(",
            "test_search("
        ]
        if any(m in source for m in skip_markers):
            return False
        return any(m in source for m in keep_markers)

    def load(self):
        with self._lock:
            # Ensure relative paths (../data/...) resolve as in the notebook
            os.chdir(self.path.parent)
            nb = nbformat.read(str(self.path), as_version=4)
            g: Dict[str, Any] = {"__name__": "__main__", "__file__": str(self.path)}
            for cell in nb.cells:
                if cell.cell_type != "code":
                    continue
                src = cell.source or ""
                if self._should_execute_cell(src):
                    exec(src, g)
            self.globals = g
            self.mtime = self.path.stat().st_mtime

    def get(self, name: str):
        with self._lock:
            return self.globals.get(name)

    def maybe_reload(self):
        try:
            m = self.path.stat().st_mtime
            if m > self.mtime:
                self.load()
        except FileNotFoundError:
            pass

ipynb = IpynbModule(NOTEBOOK_PATH)
ipynb.load()

def watch_notebook():
    while True:
        time.sleep(1.0)
        ipynb.maybe_reload()

threading.Thread(target=watch_notebook, daemon=True).start()

# -----------------------------
# FastAPI app
# -----------------------------
app = FastAPI(title="RAG Chatbot API (history + streaming)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# In-memory session store (for demo/MVP)
# -----------------------------
# conv_id -> {"messages": deque[{"role": "user"|"assistant", "content": str}], "summary": Optional[str], "updated": float}
SESSIONS: Dict[str, Dict[str, Any]] = {}
MAX_TURNS = 10                 # keep last N turns verbatim
MAX_HISTORY_CHARS = 1500       # soft cap when injecting history

def get_session(conv_id: Optional[str]) -> str:
    if conv_id and conv_id in SESSIONS:
        SESSIONS[conv_id]["updated"] = time.time()
        return conv_id
    # create new
    new_id = str(uuid.uuid4())
    SESSIONS[new_id] = {"messages": deque(maxlen=2*MAX_TURNS), "summary": None, "updated": time.time()}
    return new_id

def format_history(conv_id: str) -> str:
    """
    Build a compact history block to give the LLM conversational context
    WITHOUT polluting the retrieval query.
    """
    sess = SESSIONS.get(conv_id, {})
    messages = list(sess.get("messages", []))
    text_parts = []
    # Optional running summary first
    if sess.get("summary"):
        text_parts.append(f"[Résumé de la conversation]\n{sess['summary']}\n")
    # Then recent turns
    recent = []
    char_count = 0
    for m in reversed(messages):
        line = f"{'Utilisateur' if m['role']=='user' else 'Assistant'}: {m['content']}\n"
        if char_count + len(line) > MAX_HISTORY_CHARS:
            break
        recent.append(line)
        char_count += len(line)
    if recent:
        text_parts.append("[Historique récent]\n" + "".join(reversed(recent)))
    return "\n".join(text_parts).strip()

# -----------------------------
# Schemas
# -----------------------------
class Source(BaseModel):
    title: Optional[str] = None
    url: Optional[str] = None
    snippet: Optional[str] = None

class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    n_results: Optional[int] = 5
    filter_by: Optional[dict] = None

class ChatResponse(BaseModel):
    answer: str
    sources: List[Source] = []
    conversation_id: str

@app.get("/")
def root():
    return {"message": "RAG Chatbot API is running. See /docs for usage."}

@app.get("/health")
def health():
    answer_ok = True  # we build answers here
    collection = ipynb.get("collection")
    status = {"status": "ok", "has_answer": answer_ok, "notebook": str(NOTEBOOK_PATH)}
    try:
        if collection:
            status["collection_count"] = int(collection.count())
            status["collection_name"] = ipynb.get("Config").COLLECTION_NAME
    except Exception as e:
        status["collection_error"] = str(e)
    return status

# -----------------------------
# Core: history-aware RAG (non-streaming)
# -----------------------------
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    conv_id = get_session(req.conversation_id)
    # Append user message to history
    SESSIONS[conv_id]["messages"].append({"role": "user", "content": req.message})

    # 1) Retrieval using ONLY current user message
    search_system = ipynb.get("search_system")
    build_context = ipynb.get("build_context")
    Config = ipynb.get("Config")
    SYSTEM_PROMPT = ipynb.get("SYSTEM_PROMPT")

    n = req.n_results or Config.N_RESULTS_DEFAULT
    results = search_system.search(
        question=req.message,
        n_results=n,
        filter_by=req.filter_by,
        group_by_source=True
    )
    context_docs = build_context(results)

    # 2) Build generation prompt with history injected
    history_block = format_history(conv_id)
    combined_context = ""
    if history_block:
        combined_context += f"[Historique de la conversation]\n{history_block}\n\n"
    combined_context += f"[Contexte documentaire]\n{context_docs}"

    build_user_prompt = ipynb.get("build_user_prompt")
    user_prompt = build_user_prompt(req.message, combined_context)

    # 3) Generate via Ollama (same model as notebook)
    import ollama
    response = ollama.generate(
        model=Config.LLM_MODEL,
        prompt=user_prompt,
        system=SYSTEM_PROMPT,
        stream=False
    )
    answer_text = response.get("response", "")

    # 4) Save assistant turn
    SESSIONS[conv_id]["messages"].append({"role": "assistant", "content": answer_text})
    SESSIONS[conv_id]["updated"] = time.time()

    # 5) Return mapped sources
    ui_sources = []
    for r in results:
        title = r["metadata"].get("source_file")
        ui_sources.append({"title": title, "url": None, "snippet": None})

    return ChatResponse(answer=answer_text, sources=ui_sources, conversation_id=conv_id)

# -----------------------------
# Streaming endpoint (SSE-like using StreamingResponse)
# -----------------------------
@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """
    Returns a text/event-stream-like stream (simple text chunks).
    Frontend will read as a stream and render progressively.
    """
    conv_id = get_session(req.conversation_id)
    # Save user message
    SESSIONS[conv_id]["messages"].append({"role": "user", "content": req.message})

    search_system = ipynb.get("search_system")
    build_context = ipynb.get("build_context")
    Config = ipynb.get("Config")
    SYSTEM_PROMPT = ipynb.get("SYSTEM_PROMPT")
    build_user_prompt = ipynb.get("build_user_prompt")

    n = req.n_results or Config.N_RESULTS_DEFAULT
    results = search_system.search(
        question=req.message,
        n_results=n,
        filter_by=req.filter_by,
        group_by_source=True
    )
    context_docs = build_context(results)
    history_block = format_history(conv_id)

    combined_context = ""
    if history_block:
        combined_context += f"[Historique de la conversation]\n{history_block}\n\n"
    combined_context += f"[Contexte documentaire]\n{context_docs}"
    user_prompt = build_user_prompt(req.message, combined_context)

    import ollama

    def token_generator():
        full_text = []
        try:
            for chunk in ollama.generate(
                model=Config.LLM_MODEL,
                prompt=user_prompt,
                system=SYSTEM_PROMPT,
                stream=True
            ):
                piece = chunk.get("response", "")
                if piece:
                    full_text.append(piece)
                    # Send raw text chunks (you can also send SSE format if you prefer)
                    yield piece
            # Append a delimiter we can detect client-side to know it's done
            yield "\n<<END_OF_ANSWER>>\n"
        except Exception as e:
            yield f"\n[Erreur]: {e}\n<<END_OF_ANSWER>>\n"
        finally:
            # Save assistant turn and mark updated
            text = "".join(full_text).strip()
            if text:
                SESSIONS[conv_id]["messages"].append({"role": "assistant", "content": text})
                SESSIONS[conv_id]["updated"] = time.time()

    return StreamingResponse(token_generator(), media_type="text/plain")

# -----------------------------
# Optional: reset conversation
# -----------------------------
@app.post("/reset")
def reset_conversation(conv_id: Optional[str] = None):
    if conv_id and conv_id in SESSIONS:
        del SESSIONS[conv_id]
        return {"ok": True}
    # reset all (dev only)
    SESSIONS.clear()
    return {"ok": True}
