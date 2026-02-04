# api/app.py
"""
FastAPI RAG Chatbot with out-of-context detection and Carbon Emission Tracking
Uses direct imports instead of notebook loading for reliability
"""

import time
import uuid
import csv
from pathlib import Path
from datetime import datetime
from collections import deque
from typing import Optional, List, Dict, Any
from contextlib import contextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import ollama

try:
    from codecarbon import EmissionsTracker
    CODECARBON_AVAILABLE = True
except ImportError:
    CODECARBON_AVAILABLE = False
    print("⚠️  CodeCarbon not installed. Carbon tracking disabled.")
    print("   Install with: pip install codecarbon")

# Import RAG components (they initialize automatically on import)
from rag_components import (
    Config,
    SYSTEM_PROMPT,
    OUT_OF_CONTEXT_MESSAGE,
    build_user_prompt_with_context,
    clean_response,
    relevance_checker,
    advanced_search,
    collection,
    history_store,
    conversation_manager,
)

print("✅ RAG components imported successfully!")

# -----------------------------
# Carbon Tracking Setup
# -----------------------------
class CarbonTracker:
    """Manages carbon emission tracking for API calls"""
    
    def __init__(self):
        self.emissions_file = Config.CARBON_DIR / "emissions.csv"
        self.tracker = None
        self.enabled = CODECARBON_AVAILABLE
        
        if self.enabled:
            # Create CSV file with headers if it doesn't exist
            if not self.emissions_file.exists():
                self.emissions_file.parent.mkdir(parents=True, exist_ok=True)
                with open(self.emissions_file, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        'timestamp',
                        'endpoint',
                        'conversation_id',
                        'duration_seconds',
                        'emissions_kg',
                        'energy_consumed_kwh',
                        'model',
                        'question_length',
                        'answer_length'
                    ])
                print(f"✅ Created carbon emissions file: {self.emissions_file}")
    
    @contextmanager
    def track(self, endpoint: str, conv_id: str, metadata: Dict[str, Any] = None):
        """Context manager for tracking emissions during an API call"""
        if not self.enabled:
            yield None
            return
        
        metadata = metadata or {}
        start_time = time.time()
        
        # Start tracking
        tracker = EmissionsTracker(
            project_name="DeepQuery_RAG_API",
            output_dir=str(Config.CARBON_DIR),
            save_to_file=False,  # We'll save manually to our custom CSV
            log_level="error"    # Reduce verbosity
        )
        
        try:
            tracker.start()
            yield tracker
        finally:
            # Stop tracking and get emissions
            emissions_data = tracker.stop()
            duration = time.time() - start_time
            
            # emissions_data is in kg CO2
            emissions_kg = emissions_data if emissions_data else 0.0
            
            # Log to our custom CSV
            self._log_emission(
                endpoint=endpoint,
                conv_id=conv_id,
                duration=duration,
                emissions_kg=emissions_kg,
                energy_kwh=tracker._total_energy.kWh if hasattr(tracker, '_total_energy') else 0.0,
                metadata=metadata
            )
    
    def _log_emission(self, endpoint: str, conv_id: str, duration: float, 
                     emissions_kg: float, energy_kwh: float, metadata: Dict):
        """Log emission data to CSV"""
        try:
            with open(self.emissions_file, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    datetime.now().isoformat(),
                    endpoint,
                    conv_id,
                    f"{duration:.2f}",
                    f"{emissions_kg:.6f}",
                    f"{energy_kwh:.6f}",
                    metadata.get('model', 'unknown'),
                    metadata.get('question_length', 0),
                    metadata.get('answer_length', 0)
                ])
        except Exception as e:
            print(f"⚠️  Error logging emissions: {e}")
    
    def get_total_emissions(self) -> Dict[str, float]:
        """Get total emissions from all API calls and CodeCarbon's main file"""
        total_emissions = 0.0
        total_energy = 0.0
        total_calls = 0
        
        # 1. Lire le fichier CodeCarbon standard
        codecarbon_file = Config.CARBON_DIR / "emissions.csv"
        
        if codecarbon_file.exists():
            with open(codecarbon_file, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # CodeCarbon utilise 'emissions' et 'energy_consumed'
                    total_emissions += float(row.get('emissions', 0))
                    total_energy += float(row.get('energy_consumed', 0))
                    total_calls += 1
        
        # 2. Lire le fichier API custom (si différent)
        if self.emissions_file.exists() and self.emissions_file != codecarbon_file:
            with open(self.emissions_file, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    total_emissions += float(row.get('emissions_kg', 0))
                    total_energy += float(row.get('energy_consumed_kwh', 0))
                    total_calls += 1
        
        return {
            "total_emissions_kg": total_emissions,
            "total_energy_kwh": total_energy,
            "total_calls": total_calls,
            "emissions_file": str(codecarbon_file)
        }

# Initialize carbon tracker
carbon_tracker = CarbonTracker()

# -----------------------------
# FastAPI app
# -----------------------------
app = FastAPI(title="DeepQuery - RAG Chatbot API with Carbon Tracking")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Session Management
# -----------------------------
SESSIONS: Dict[str, Dict[str, Any]] = {}
MAX_TURNS = 10
MAX_HISTORY_CHARS = 1500

def get_session(conv_id: Optional[str]) -> str:
    """Get or create a conversation session"""
    if conv_id and conv_id in SESSIONS:
        SESSIONS[conv_id]["updated"] = time.time()
        return conv_id
    
    new_id = conv_id or str(uuid.uuid4())[:8]
    conversation_manager.get_or_create_session(new_id)
    
    SESSIONS[new_id] = {
        "messages": conversation_manager.sessions[new_id],
        "summary": None,
        "updated": time.time()
    }
    
    return new_id

def format_history(conv_id: str) -> str:
    """Build compact history block for LLM context"""
    return conversation_manager.format_history(conv_id)

# -----------------------------
# Schemas
# -----------------------------
class Source(BaseModel):
    title: Optional[str] = None
    url: Optional[str] = None
    snippet: Optional[str] = None
    relevance: Optional[float] = None

class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    n_results: Optional[int] = 5
    filter_by: Optional[dict] = None

class ChatResponse(BaseModel):
    answer: str
    sources: List[Source] = []
    conversation_id: str
    is_out_of_context: bool = False
    relevance_score: Optional[float] = None
    reason: Optional[str] = None
    carbon_emissions_kg: Optional[float] = None

# -----------------------------
# Endpoints
# -----------------------------
@app.get("/")
def root():
    return {
        "message": "DeepQuery RAG Chatbot API with Carbon Tracking",
        "carbon_tracking": carbon_tracker.enabled,
        "docs": "/docs",
        "health": "/health",
        "emissions": "/carbon/stats"
    }

@app.get("/health")
def health():
    """Health check endpoint"""
    status = {
        "status": "ok",
        "carbon_tracking_enabled": carbon_tracker.enabled,
        "components_loaded": {
            "collection": collection is not None,
            "relevance_checker": relevance_checker is not None,
            "advanced_search": advanced_search is not None,
            "Config": Config is not None,
        }
    }
    
    try:
        if collection:
            status["collection_count"] = int(collection.count())
            status["collection_name"] = Config.COLLECTION_NAME
            status["thresholds"] = {
                "min_top_score": Config.MIN_TOP_SCORE,
                "min_relevant_docs": Config.MIN_RELEVANT_DOCS,
                "min_relevance_score": Config.MIN_RELEVANCE_SCORE
            }
    except Exception as e:
        status["error"] = str(e)
    
    return status

@app.get("/carbon/stats")
def carbon_stats():
    """Get total carbon emissions statistics"""
    return carbon_tracker.get_total_emissions()

# -----------------------------
# Core RAG function
# -----------------------------
def execute_rag_query(
    question: str,
    conv_id: str,
    n_results: int = 5,
    filter_by: Optional[Dict] = None
) -> Dict[str, Any]:
    """Execute RAG query with out-of-context detection"""
    
    relevance_check = relevance_checker.check_relevance(question, n_results=n_results)
    
    if not relevance_check['is_relevant']:
        return {
            "answer": OUT_OF_CONTEXT_MESSAGE,
            "sources": [],
            "is_out_of_context": True,
            "relevance_score": relevance_check['top_score'],
            "reason": relevance_check['reason'],
            "context_length": 0
        }
    
    search_results = advanced_search.search(
        question=question,
        n_results=n_results,
        filter_by=filter_by,
        min_score=Config.MIN_RELEVANCE_SCORE
    )
    
    if not search_results['chunks']:
        return {
            "answer": "Je n'ai pas trouvé d'informations pertinentes dans ma base documentaire.",
            "sources": [],
            "is_out_of_context": False,
            "relevance_score": relevance_check['top_score'],
            "context_length": 0
        }
    
    context_parts = []
    sources = []
    
    for chunk in search_results['chunks']:
        meta = chunk['metadata']
        content = chunk['content']
        
        chunk_text = f"""[Source: {meta.get('file', 'Unknown')}]"""
        if meta.get('topic'):
            chunk_text += f" [Topic: {meta['topic']}]"
        chunk_text += f"\n{content}\n"
        
        if len("\n\n".join(context_parts + [chunk_text])) > Config.MAX_CONTEXT_CHARS:
            break
        
        context_parts.append(chunk_text)
        sources.append({
            "file": meta.get('file', 'Unknown'),
            "topic": meta.get('topic'),
            "relevance": chunk['score']
        })
    
    context = "\n\n".join(context_parts)
    history_block = format_history(conv_id)
    
    enhanced_system = SYSTEM_PROMPT
    if history_block:
        enhanced_system += f"\n\n[Historique de la conversation]\n{history_block}"
    
    user_prompt = build_user_prompt_with_context(question, context)
    
    return {
        "system_prompt": enhanced_system,
        "user_prompt": user_prompt,
        "sources": sources,
        "is_out_of_context": False,
        "relevance_score": relevance_check['top_score'],
        "context_length": len(context)
    }

# -----------------------------
# Chat endpoints with Carbon Tracking
# -----------------------------
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Main chat endpoint with carbon tracking"""
    conv_id = get_session(req.conversation_id)
    SESSIONS[conv_id]["messages"].append({"role": "user", "content": req.message})
    
    # Start carbon tracking
    start_time = time.time()
    tracker = None
    if carbon_tracker.enabled:
        from codecarbon import EmissionsTracker
        tracker = EmissionsTracker(
            project_name="DeepQuery_RAG_API",
            output_dir=str(Config.CARBON_DIR),
            save_to_file=False,
            log_level="error"
        )
        tracker.start()
    
    try:
        # Execute RAG query
        rag_result = execute_rag_query(
            question=req.message,
            conv_id=conv_id,
            n_results=req.n_results or 10,
            filter_by=req.filter_by
        )
        
        if rag_result["is_out_of_context"]:
            answer_text = rag_result["answer"]
            
            conversation_manager.add_exchange(
                session_id=conv_id,
                question=req.message,
                answer=answer_text
            )
            
            if history_store:
                history_store.append(
                    session_id=conv_id,
                    item={
                        "question": req.message,
                        "answer": answer_text,
                        "is_out_of_context": True,
                        "reason": rag_result.get("reason")
                    }
                )
            
            SESSIONS[conv_id]["messages"].append({"role": "assistant", "content": answer_text})
            
            return ChatResponse(
                answer=answer_text,
                sources=[],
                conversation_id=conv_id,
                is_out_of_context=True,
                relevance_score=rag_result["relevance_score"],
                reason=rag_result["reason"]
            )
        
        response = ollama.chat(
            model=Config.LLM_MODEL,
            messages=[
                {"role": "system", "content": rag_result["system_prompt"]},
                {"role": "user", "content": rag_result["user_prompt"]}
            ],
            options={
                "temperature": 0,      # ← Déterministe, pas de créativité
                "top_p": 0.9,
                "top_k": 40,
            }
        )
        
        answer_text = response['message']['content'].strip()
        answer_text = clean_response(answer_text)
        
        conversation_manager.add_exchange(
            session_id=conv_id,
            question=req.message,
            answer=answer_text
        )
        
        if history_store:
            history_store.append(
                session_id=conv_id,
                item={
                    "question": req.message,
                    "answer": answer_text,
                    "relevance_score": rag_result.get("relevance_score"),
                    "is_out_of_context": False,
                    "sources": [s["file"] for s in rag_result.get("sources", [])]
                }
            )
        
        SESSIONS[conv_id]["messages"].append({"role": "assistant", "content": answer_text})
        SESSIONS[conv_id]["updated"] = time.time()
        
        ui_sources = [
            Source(title=s["file"], relevance=s["relevance"])
            for s in rag_result["sources"]
        ]
        
        return ChatResponse(
            answer=answer_text,
            sources=ui_sources,
            conversation_id=conv_id,
            is_out_of_context=False,
            relevance_score=rag_result["relevance_score"]
        )
    
    finally:
        # Stop carbon tracking and log
        if tracker:
            emissions = tracker.stop()
            duration = time.time() - start_time
            carbon_tracker._log_emission(
                endpoint="/chat",
                conv_id=conv_id,
                duration=duration,
                emissions_kg=emissions if emissions else 0.0,
                energy_kwh=tracker._total_energy.kWh if hasattr(tracker, '_total_energy') else 0.0,
                metadata={
                    "model": Config.LLM_MODEL,
                    "question_length": len(req.message),
                    "answer_length": len(answer_text) if 'answer_text' in locals() else 0
                }
            )

@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """Streaming chat endpoint with carbon tracking"""
    conv_id = get_session(req.conversation_id)
    SESSIONS[conv_id]["messages"].append({"role": "user", "content": req.message})
    
    # Execute RAG query
    rag_result = execute_rag_query(
        question=req.message,
        conv_id=conv_id,
        n_results=req.n_results or 10,
        filter_by=req.filter_by
    )
    
    def token_generator():
        # Start carbon tracking
        start_time = time.time()
        tracker = None
        if carbon_tracker.enabled:
            from codecarbon import EmissionsTracker
            tracker = EmissionsTracker(
                project_name="DeepQuery_RAG_API",
                output_dir=str(Config.CARBON_DIR),
                save_to_file=False,
                log_level="error"
            )
            tracker.start()
        
        try:
            if rag_result["is_out_of_context"]:
                answer = rag_result["answer"]
                words = answer.split()
                for word in words:
                    yield word + " "
                    time.sleep(0.02)
                yield "\n<<END_OF_ANSWER>>\n"
                
                conversation_manager.add_exchange(
                    session_id=conv_id,
                    question=req.message,
                    answer=answer
                )
                
                if history_store:
                    history_store.append(
                        session_id=conv_id,
                        item={
                            "question": req.message,
                            "answer": answer,
                            "is_out_of_context": True,
                            "reason": rag_result.get("reason")
                        }
                    )
                
                session_ref = SESSIONS.get(conv_id)
                if session_ref is not None:
                    session_ref["messages"].append({"role": "assistant", "content": answer})
                    session_ref["updated"] = time.time()
                return
            
            # Stream normal answer
            full_text = []
            session_ref = SESSIONS.get(conv_id)
            
            try:
                for chunk in ollama.chat(
                    model=Config.LLM_MODEL,
                    messages=[
                        {"role": "system", "content": rag_result["system_prompt"]},
                        {"role": "user", "content": rag_result["user_prompt"]}
                    ],
                    stream=True,
                    options={
                        "temperature": 0,      
                        "top_p": 0.9,
                        "top_k": 40,
                    }
                ):
                    if 'message' in chunk and 'content' in chunk['message']:
                        piece = chunk['message']['content']
                        if piece:
                            full_text.append(piece)
                            yield piece
                
                yield "\n<<END_OF_ANSWER>>\n"
            
            except Exception as e:
                yield f"\n[Erreur]: {e}\n<<END_OF_ANSWER>>\n"
            
            finally:
                text = "".join(full_text).strip()
                if session_ref is not None and text:
                    text = clean_response(text)
                    
                    conversation_manager.add_exchange(
                        session_id=conv_id,
                        question=req.message,
                        answer=text
                    )
                    
                    if history_store:
                        history_store.append(
                            session_id=conv_id,
                            item={
                                "question": req.message,
                                "answer": text,
                                "relevance_score": rag_result.get("relevance_score"),
                                "is_out_of_context": False,
                                "sources": [s["file"] for s in rag_result.get("sources", [])]
                            }
                        )
                    
                    session_ref["messages"].append({"role": "assistant", "content": text})
                    session_ref["updated"] = time.time()
        
        finally:
            # Stop carbon tracking and log
            if tracker:
                emissions = tracker.stop()
                duration = time.time() - start_time
                answer_len = len("".join(full_text)) if 'full_text' in locals() else 0
                carbon_tracker._log_emission(
                    endpoint="/chat/stream",
                    conv_id=conv_id,
                    duration=duration,
                    emissions_kg=emissions if emissions else 0.0,
                    energy_kwh=tracker._total_energy.kWh if hasattr(tracker, '_total_energy') else 0.0,
                    metadata={
                        "model": Config.LLM_MODEL,
                        "question_length": len(req.message),
                        "answer_length": answer_len
                    }
                )
    
    return StreamingResponse(token_generator(), media_type="text/plain")

# -----------------------------
# Utility endpoints
# -----------------------------
@app.post("/reset")
def reset_conversation(conv_id: Optional[str] = None):
    """Reset conversation history"""
    if conv_id and conv_id in SESSIONS:
        SESSIONS[conv_id]["messages"].clear()
        SESSIONS[conv_id]["summary"] = None
        return {"ok": True, "message": f"Conversation {conv_id} reset"}
    return {"ok": False, "error": "Conversation ID invalid"}

@app.get("/conversation/{conv_id}")
def get_conversation(conv_id: str):
    """Get conversation history"""
    if conv_id not in SESSIONS:
        return {"ok": False, "error": "Conversation not found"}
    
    sess = SESSIONS[conv_id]
    return {
        "ok": True,
        "conversation_id": conv_id,
        "messages": list(sess["messages"]),
        "summary": sess.get("summary"),
        "updated": sess["updated"]
    }

if __name__ == "__main__":
    import uvicorn
    print(f"\nCarbon tracking: {'ENABLED' if carbon_tracker.enabled else '❌ DISABLED'}")
    if carbon_tracker.enabled:
        print(f"Emissions file: {carbon_tracker.emissions_file}")
    uvicorn.run(app, host="0.0.0.0", port=8000)