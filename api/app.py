# api/app.py
"""
FastAPI RAG Chatbot with out-of-context detection
Uses direct imports instead of notebook loading for reliability
"""

import time
import uuid
from collections import deque
from typing import Optional, List, Dict, Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import ollama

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
    history_store,          # ← For persistence
    conversation_manager,   # ← For session management
)

print("✅ RAG components imported successfully!")

# -----------------------------
# FastAPI app
# -----------------------------
app = FastAPI(title="RAG Chatbot API with out-of-context detection")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Session Management (using ConversationManager from rag_components)
# -----------------------------
# Note: We keep SESSIONS dict for backward compatibility with existing endpoints
# but the core conversation logic now uses conversation_manager

SESSIONS: Dict[str, Dict[str, Any]] = {}
MAX_TURNS = 10
MAX_HISTORY_CHARS = 1500

def get_session(conv_id: Optional[str]) -> str:
    """Get or create a conversation session"""
    # Generate or use existing session_id
    if conv_id and conv_id in SESSIONS:
        SESSIONS[conv_id]["updated"] = time.time()
        return conv_id
    
    # Create new session
    new_id = conv_id or str(uuid.uuid4())[:8]
    
    # Initialize in conversation_manager
    conversation_manager.get_or_create_session(new_id)
    
    # Keep SESSIONS dict in sync for backward compatibility
    SESSIONS[new_id] = {
        "messages": conversation_manager.sessions[new_id],
        "summary": None,
        "updated": time.time()
    }
    
    return new_id

def format_history(conv_id: str) -> str:
    """Build compact history block for LLM context"""
    # Use conversation_manager's format_history method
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

class RelevanceTestRequest(BaseModel):
    question: str

class RelevanceTestResponse(BaseModel):
    is_relevant: bool
    top_score: float
    relevant_count: int
    reason: str

# -----------------------------
# Endpoints
# -----------------------------
@app.get("/")
def root():
    return {
        "message": "RAG Chatbot API with out-of-context detection is running.",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health")
def health():
    """Health check endpoint"""
    status = {
        "status": "ok",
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
    
    # STEP 1: Check relevance
    relevance_check = relevance_checker.check_relevance(question, n_results=n_results)
    
    # If out of context, return refusal immediately
    if not relevance_check['is_relevant']:
        return {
            "answer": OUT_OF_CONTEXT_MESSAGE,
            "sources": [],
            "is_out_of_context": True,
            "relevance_score": relevance_check['top_score'],
            "reason": relevance_check['reason'],
            "context_length": 0
        }
    
    # STEP 2: Search for relevant documents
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
    
    # STEP 3: Build context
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
    
    # STEP 4: Build prompts with history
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
# Chat endpoints
# -----------------------------
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Main chat endpoint"""
    conv_id = get_session(req.conversation_id)
    SESSIONS[conv_id]["messages"].append({"role": "user", "content": req.message})
    
    # Execute RAG query
    rag_result = execute_rag_query(
        question=req.message,
        conv_id=conv_id,
        n_results=req.n_results or 10,
        filter_by=req.filter_by
    )
    
    # If out of context, return immediately
    if rag_result["is_out_of_context"]:
        answer_text = rag_result["answer"]
        
        # Update conversation_manager
        conversation_manager.add_exchange(
            session_id=conv_id,
            question=req.message,
            answer=answer_text
        )
        
        # Persist to history file (if enabled)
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
        
        # Keep SESSIONS in sync
        SESSIONS[conv_id]["messages"].append({"role": "assistant", "content": answer_text})
        
        return ChatResponse(
            answer=answer_text,
            sources=[],
            conversation_id=conv_id,
            is_out_of_context=True,
            relevance_score=rag_result["relevance_score"],
            reason=rag_result["reason"]
        )
    
    # Generate answer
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
    
    # Update conversation_manager
    conversation_manager.add_exchange(
        session_id=conv_id,
        question=req.message,
        answer=answer_text
    )
    
    # Persist to history file (if enabled)
    if history_store:
        history_store.append(
            session_id=conv_id,
            item={
                "question": req.message,
                "answer": answer_text,
                "relevance_score": rag_result.get("relevance_score"),
                "is_out_of_context": rag_result.get("is_out_of_context", False),
                "sources": [s["file"] for s in rag_result.get("sources", [])]
            }
        )
    
    # Keep SESSIONS in sync for backward compatibility
    SESSIONS[conv_id]["messages"].append({"role": "assistant", "content": answer_text})
    SESSIONS[conv_id]["updated"] = time.time()
    
    # Format sources
    ui_sources = [
        Source(
            title=s["file"],
            relevance=s["relevance"]
        )
        for s in rag_result["sources"]
    ]
    
    return ChatResponse(
        answer=answer_text,
        sources=ui_sources,
        conversation_id=conv_id,
        is_out_of_context=False,
        relevance_score=rag_result["relevance_score"]
    )

@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """Streaming chat endpoint"""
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
        # If out of context, stream refusal message
        if rag_result["is_out_of_context"]:
            answer = rag_result["answer"]
            words = answer.split()
            for word in words:
                yield word + " "
                time.sleep(0.02)
            yield "\n<<END_OF_ANSWER>>\n"
            
            # Update conversation_manager
            conversation_manager.add_exchange(
                session_id=conv_id,
                question=req.message,
                answer=answer
            )
            
            # Persist to history file (if enabled)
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
            
            # Keep SESSIONS in sync
            session_ref = SESSIONS.get(conv_id)
            if session_ref is not None:
                session_ref["messages"].append({
                    "role": "assistant",
                    "content": answer
                })
                session_ref["updated"] = time.time()
            return
        
        # Otherwise, stream normal answer
        full_text = []
        session_ref = SESSIONS.get(conv_id)
        
        try:
            for chunk in ollama.chat(
                model=Config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": rag_result["system_prompt"]},
                    {"role": "user", "content": rag_result["user_prompt"]}
                ],
                stream=True , 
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
                # Clean the response
                text = clean_response(text)
                
                # Update conversation_manager
                conversation_manager.add_exchange(
                    session_id=conv_id,
                    question=req.message,
                    answer=text
                )
                
                # Persist to history file (if enabled)
                if history_store:
                    history_store.append(
                        session_id=conv_id,
                        item={
                            "question": req.message,
                            "answer": text,
                            "relevance_score": rag_result.get("relevance_score"),
                            "is_out_of_context": rag_result.get("is_out_of_context", False),
                            "sources": [s["file"] for s in rag_result.get("sources", [])]
                        }
                    )
                
                # Keep SESSIONS in sync
                session_ref["messages"].append({
                    "role": "assistant",
                    "content": text
                })
                session_ref["updated"] = time.time()
    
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

@app.post("/test-relevance", response_model=RelevanceTestResponse)
def test_relevance(req: RelevanceTestRequest):
    """Test question relevance"""
    result = relevance_checker.check_relevance(req.question, n_results=5)
    
    return RelevanceTestResponse(
        is_relevant=result['is_relevant'],
        top_score=result['top_score'],
        relevant_count=result['relevant_count'],
        reason=result['reason']
    )

@app.get("/test-relevance")
def test_relevance_get(question: str):
    """Test question relevance (GET)"""
    result = relevance_checker.check_relevance(question, n_results=5)
    
    return {
        "is_relevant": result['is_relevant'],
        "top_score": result['top_score'],
        "relevant_count": result['relevant_count'],
        "reason": result['reason']
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
