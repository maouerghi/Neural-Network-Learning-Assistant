#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
rag_tutor.py
RAG Tutor = Retrieval (Chroma) + LLM (Ollama) + caches + history per terminal session

Usage (recommended):
  # One terminal = one session
  export RAG_SESSION_ID=$(uuidgen | cut -c1-8)

  python rag_tutor.py -q "Comment créer un CNN en PyTorch ?"
  python rag_tutor.py -q "Comment l'entraîner ?"

Or explicit session:
  python rag_tutor.py -s s1 -q "..."
"""

import os
import json
import hashlib
import re
import argparse
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
from collections import defaultdict

import chromadb
from sentence_transformers import SentenceTransformer
from codecarbon import EmissionsTracker
import ollama


# =========================
# Config
# =========================
class Config:
    # Paths
    DB_DIR = Path("./data/chroma_db")
    CARBON_DIR = Path("./data/carbon")
    CACHE_DIR = Path("./data/cache")

    # Models
    EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
    LLM_MODEL = "deepseek-coder"

    # Chroma
    COLLECTION_NAME = "rag_documents"

    # Retrieval
    N_RESULTS_DEFAULT = 5
    MAX_RESULTS = 10
    DISTANCE_THRESHOLD = 0.6  # keep results with dist <= threshold

    # Context
    MAX_CONTEXT_CHARS = 3000
    MAX_CHARS_PER_CHUNK = 1200

    # Cache
    USE_SEARCH_CACHE = True
    SEARCH_CACHE_FILE = CACHE_DIR / "search_cache.json"
    USE_QA_CACHE = True
    QA_CACHE_FILE = CACHE_DIR / "qa_cache.json"

    # History (conversation memory)
    USE_HISTORY = True
    HISTORY_FILE = CACHE_DIR / "history.jsonl"  # json lines
    HISTORY_MAX_TURNS = 4        # inject last N Q/A turns in the prompt
    HISTORY_MAX_CHARS = 1200     # cap injected history chars


Config.CARBON_DIR.mkdir(parents=True, exist_ok=True)
Config.CACHE_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# Prompts
# =========================
SYSTEM_PROMPT = """Tu es un tuteur IA expert en Deep Learning et Python.

Tu aides des étudiants sur :
- PyTorch, TensorFlow, scikit-learn
- Réseaux de neurones (CNN, RNN, Transformers)
- Transfer Learning, Fine-tuning
- Évaluation, métriques, optimisation
- Impact environnemental (CodeCarbon)

RÈGLES OBLIGATOIRES :
1) Réponds à la question posée uniquement. Ne change jamais de sujet (ex: CNN ≠ RNN/LSTM).
2) Appuie-toi d'abord sur le CONTEXTE fourni. Ne rajoute des infos externes que si nécessaire, et marque-les : "[Note complémentaire]".
3) Si le CONTEXTE ne permet pas de répondre, dis-le clairement et demande une précision utile.
4) Si la question demande "comment faire" ou "comment créer", tu peux donner un exemple minimal de code.
5) Ne produis jamais de code d'une architecture différente de celle demandée.
6) Quand le code est demandé il doit etre complet et avec sens et sans beaucoup de commentaire.
7) Ne répète pas les lignes/phrases (pas de spam).
"""

def format_history_for_prompt(history_items: List[Dict], max_turns: int, max_chars: int) -> str:
    """
    history_items: list of dicts: {question, answer, timestamp, ...}
    returns: short history text for prompt injection
    """
    if not history_items:
        return ""

    recent = history_items[-max_turns:]
    lines = []
    for i, h in enumerate(recent, 1):
        q = (h.get("question") or "").strip()
        a = (h.get("answer") or "").strip()

        a = re.sub(r"\s+", " ", a)
        if len(a) > 300:
            a = a[:300] + "..."

        if q:
            lines.append(f"{i}) Q: {q}\n   A: {a}")

    txt = "\n".join(lines).strip()
    return txt[:max_chars]


def build_user_prompt(question: str, context: str, history_text: str = "") -> str:
    history_block = ""
    if history_text:
        history_block = f"""HISTORIQUE (résumé des échanges précédents) :
{history_text}

"""

    return f"""{history_block}CONTEXTE (à utiliser en priorité) :
{context}

QUESTION :
{question}

RÈGLES :
- Réponds uniquement sur le sujet demandé.
- Si tu proposes du code, il doit être complet, minimal, exécutable, sans "..." ni code cassé.
- Interdit de répéter la même ligne/phrase (pas de spam).
- Maximum 12 lignes de texte (hors code).

FORMAT CONSEILLÉ :
1) Explication (3-6 lignes)
2) Étapes (courtes)
3) Exemple minimal (si demandé / si la question contient "comment")
4) Erreurs fréquentes (3 bullets)

Réponse :"""


# =========================
# Caches
# =========================
class SearchCache:
    """Cache for retrieval results (Chroma query output after filtering/grouping)"""

    def __init__(self, cache_file: Path):
        self.cache_file = cache_file
        self.cache = self._load()

    def _load(self) -> Dict:
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save(self):
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_file, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, ensure_ascii=False, indent=2)

    def _hash_query(self, query: str, params: Dict) -> str:
        safe_params = params or {}
        payload = {
            "query": query.strip(),
            "params": safe_params,
            "embedding_model": Config.EMBEDDING_MODEL,
            "collection": Config.COLLECTION_NAME,
            "distance_threshold": Config.DISTANCE_THRESHOLD,
            "max_results": Config.MAX_RESULTS,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def get(self, query: str, params: Dict) -> Optional[Dict]:
        key = self._hash_query(query, params)
        return self.cache.get(key)

    def set(self, query: str, params: Dict, results: List[Dict]):
        key = self._hash_query(query, params)
        self.cache[key] = {
            "timestamp": datetime.utcnow().isoformat(),
            "results": results,
        }
        self._save()

    def __len__(self):
        return len(self.cache)


class QACache:
    """Cache for final answers (LLM output). We store results for exact same payload."""

    def __init__(self, cache_file: Path):
        self.cache_file = cache_file
        self.cache = self._load()

    def _load(self) -> Dict:
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save(self):
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_file, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, ensure_ascii=False, indent=2)

    def make_key(self, payload: Dict) -> str:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def get_by_key(self, key: str) -> Optional[Dict]:
        return self.cache.get(key)

    def set_by_key(self, key: str, value: Dict):
        self.cache[key] = value
        self._save()

    def __len__(self):
        return len(self.cache)


# =========================
# History store (jsonl) per session
# =========================
class HistoryStore:
    """Append-only history in json lines, with session_id"""

    def __init__(self, history_file: Path):
        self.history_file = history_file
        self.history_file.parent.mkdir(parents=True, exist_ok=True)

    def append(self, session_id: str, item: Dict):
        obj = dict(item)
        obj["session_id"] = session_id
        obj.setdefault("timestamp", datetime.utcnow().isoformat())
        with open(self.history_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def load_session(self, session_id: str) -> List[Dict]:
        if not self.history_file.exists():
            return []

        items = []
        with open(self.history_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("session_id") == session_id:
                    items.append(obj)
        return items

    def count_lines(self) -> int:
        if not self.history_file.exists():
            return 0
        with open(self.history_file, "r", encoding="utf-8") as f:
            return sum(1 for _ in f)


# =========================
# Retrieval
# =========================
class AdvancedSearch:
    """Semantic search on Chroma with filtering, grouping, and caching"""

    def __init__(self, collection, embedding_model: SentenceTransformer, cache: Optional[SearchCache] = None):
        self.collection = collection
        self.embedding_model = embedding_model
        self.cache = cache

    def search(
        self,
        question: str,
        n_results: int = Config.N_RESULTS_DEFAULT,
        distance_threshold: float = Config.DISTANCE_THRESHOLD,
        filter_by: Optional[Dict] = None,
        group_by_source: bool = True,
        verbose: bool = False,
    ) -> List[Dict]:
        question_clean = (question or "").strip()
        if not question_clean:
            return []

        cache_params = {
            "n": n_results,
            "threshold": distance_threshold,
            "filter": filter_by,
            "group_by_source": group_by_source,
        }

        # 1) Retrieval cache
        if self.cache is not None:
            cached = self.cache.get(question_clean, cache_params)
            if cached:
                if isinstance(cached, dict) and "results" in cached:
                    if verbose:
                        print("💾 Retrieval depuis cache")
                    return cached["results"]
                if isinstance(cached, list):
                    if verbose:
                        print("💾 Retrieval depuis cache (legacy)")
                    return cached

        # 2) Embed query
        query_embedding = self.embedding_model.encode(question_clean).tolist()

        # 3) Query Chroma (ask for more, then filter)
        raw = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(max(1, n_results * 2), Config.MAX_RESULTS),
            include=["documents", "metadatas", "distances"],
            where=filter_by
        )

        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        # 4) Filter by distance
        filtered = []
        for doc, meta, dist in zip(docs, metas, dists):
            if dist <= distance_threshold:
                filtered.append({
                    "content": doc,
                    "metadata": meta or {},
                    "distance": float(dist),
                })

        # 5) Group
        if group_by_source:
            filtered = self._group_by_source(filtered)

        # 6) Limit
        final_results = filtered[:n_results]

        # 7) Save cache
        if self.cache is not None:
            self.cache.set(question_clean, cache_params, final_results)

        return final_results

    def _group_by_source(self, results: List[Dict]) -> List[Dict]:
        groups = defaultdict(list)
        for r in results:
            meta = r.get("metadata") or {}
            source = meta.get("source_file", "unknown")
            section = meta.get("section_num", 0)
            key = f"{source}_{section}"
            groups[key].append(r)

        merged = []
        for group_chunks in groups.values():
            if len(group_chunks) == 1:
                merged.append(group_chunks[0])
                continue

            best = min(group_chunks, key=lambda x: x["distance"])
            merged_content = "\n\n---\n\n".join([(c.get("content") or "").strip() for c in group_chunks if c.get("content")])

            best_copy = dict(best)
            best_copy["content"] = merged_content
            merged.append(best_copy)

        return sorted(merged, key=lambda x: x["distance"])


def build_context(
    results: List[Dict],
    max_chars: int = Config.MAX_CONTEXT_CHARS,
    max_chars_per_chunk: int = Config.MAX_CHARS_PER_CHUNK
) -> str:
    """Compact stable context construction"""
    parts = []
    current = 0

    for i, r in enumerate(results, 1):
        meta = r.get("metadata") or {}
        content = (r.get("content") or "").strip()
        if not content:
            continue

        if len(content) > max_chars_per_chunk:
            content = content[:max_chars_per_chunk] + "\n[...tronqué...]\n"

        source = meta.get("source_file", "unknown")
        topic = meta.get("topic")
        section = meta.get("section_title")
        relevance = 1 - float(r.get("distance", 1.0))

        header = f"[Source {i}: {source} | rel={relevance:.2f}"
        if topic:
            header += f" | topic={topic}"
        if section:
            header += f" | section={section}"
        header += "]\n"

        chunk_text = header + content + "\n"
        if current + len(chunk_text) > max_chars:
            remaining = max_chars - current
            if remaining > 200:
                parts.append(chunk_text[:remaining] + "\n[...contexte tronqué...]\n")
            break

        parts.append(chunk_text)
        current += len(chunk_text)

    return "\n---\n".join(parts)


# =========================
# RAG Tutor class (clean)
# =========================
class RAGTutor:
    def __init__(self, collection, embedding_model, *, search_cache=None, qa_cache=None, history_store=None):
        self.search_system = AdvancedSearch(collection, embedding_model, search_cache)
        self.qa_cache = qa_cache
        self.history_store = history_store

    def answer(
        self,
        question: str,
        session_id: str,
        n_results: int = Config.N_RESULTS_DEFAULT,
        filter_by: Optional[Dict] = None,
        threshold: float = 0.5,
        verbose: bool = True
    ) -> Dict:
        question_clean = (question or "").strip()
        session_id = (session_id or "").strip()

        if not session_id:
            return self._finalize(
                {
                    "answer": "session_id manquant. Fournis --session ou export RAG_SESSION_ID=...",
                    "sources": [],
                    "carbon_emissions": 0.0,
                    "context_length": 0,
                    "num_sources": 0,
                    "threshold": threshold,
                    "session_id": session_id,
                    "from_cache": False,
                },
                session_id=session_id,
                qa_cache_key=None
            )

        if not question_clean:
            return self._finalize(
                {
                    "answer": "Question vide. Peux-tu préciser ta question ?",
                    "sources": [],
                    "carbon_emissions": 0.0,
                    "context_length": 0,
                    "num_sources": 0,
                    "threshold": threshold,
                    "session_id": session_id,
                    "from_cache": False,
                },
                session_id=session_id,
                qa_cache_key=None
            )

        llm_options = {
            "temperature": 0.15,
            "top_p": 0.9,
            "top_k": 30,
            "repeat_penalty": 1.1,
            "num_predict": 700,
        }

        # QA cache key
        qa_cache_key = None
        if self.qa_cache is not None:
            qa_payload = {
                "session_id": session_id,
                "question": question_clean,
                "n_results": n_results,
                "filter_by": filter_by,
                "threshold": threshold,
                "llm_model": Config.LLM_MODEL,
                "llm_options": llm_options,
                "system_prompt_hash": hashlib.md5(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
            }
            qa_cache_key = self.qa_cache.make_key(qa_payload)
            cached = self.qa_cache.get_by_key(qa_cache_key)
            if cached is not None:
                cached = dict(cached)
                cached["from_cache"] = True
                if verbose:
                    print("💾 Réponse depuis QA cache")
                return cached

        if verbose:
            print("\n" + "=" * 80)
            print(f"Session: {session_id} | Question: {question_clean}")
            print("=" * 80)

        tracker = EmissionsTracker(
            project_name="rag_query",
            output_dir=str(Config.CARBON_DIR),
            save_to_file=True,
            log_level="error",
        )
        tracker.start()

        try:
            if verbose:
                print("\n🔍 Recherche dans la base documentaire...")

            results = self.search_system.search(
                question=question_clean,
                n_results=n_results,
                filter_by=filter_by,
                verbose=False
            )

            if not results:
                emissions = tracker.stop()
                result_out = {
                    "answer": (
                        "Désolé, je n'ai pas trouvé de documentation pertinente pour répondre à cette question. "
                        "Peux-tu reformuler ou être plus spécifique ?"
                    ),
                    "sources": [],
                    "carbon_emissions": emissions,
                    "context_length": 0,
                    "num_sources": 0,
                    "threshold": threshold,
                    "session_id": session_id,
                    "from_cache": False,
                }
                return self._finalize(result_out, session_id=session_id, qa_cache_key=qa_cache_key)

            # Filter by relevance
            filtered = [r for r in results if (1 - r["distance"]) >= threshold]
            filtered = sorted(filtered, key=lambda r: r["distance"])[:n_results]

            if not filtered:
                emissions = tracker.stop()
                result_out = {
                    "answer": (
                        "Je n'ai pas trouvé de contenu suffisamment pertinent dans la documentation "
                        f"(seuil de pertinence = {threshold:.2f}). "
                        "Peux-tu reformuler ou être plus spécifique ?"
                    ),
                    "sources": [],
                    "carbon_emissions": emissions,
                    "context_length": 0,
                    "num_sources": 0,
                    "threshold": threshold,
                    "session_id": session_id,
                    "from_cache": False,
                }
                return self._finalize(result_out, session_id=session_id, qa_cache_key=qa_cache_key)

            if verbose:
                print(f"✅ {len(filtered)} chunks pertinents (threshold={threshold:.2f})")

            context = build_context(filtered)

            # History (session only)
            history_items = []
            history_text = ""
            if self.history_store is not None:
                history_items = self.history_store.load_session(session_id)
                history_text = format_history_for_prompt(
                    history_items,
                    max_turns=Config.HISTORY_MAX_TURNS,
                    max_chars=Config.HISTORY_MAX_CHARS
                )

            prompt = build_user_prompt(question_clean, context, history_text=history_text)

            if verbose:
                print(f"🧠 Historique injecté: {min(len(history_items), Config.HISTORY_MAX_TURNS)} tours")
                print(f"📄 Contexte: {len(context)} caractères")
                print(f"🤖 LLM: {Config.LLM_MODEL}")

            response = ollama.generate(
                model=Config.LLM_MODEL,
                prompt=prompt,
                system=SYSTEM_PROMPT,
                stream=False,
                options=llm_options
            )

            answer_text = (response.get("response") or "").strip()
            emissions = tracker.stop()

            result_out = {
                "answer": answer_text,
                "sources": [
                    {
                        "file": r["metadata"].get("source_file", "unknown"),
                        "topic": r["metadata"].get("topic"),
                        "relevance": 1 - r["distance"]
                    }
                    for r in filtered
                ],
                "carbon_emissions": emissions,
                "context_length": len(context),
                "num_sources": len(filtered),
                "threshold": threshold,
                "session_id": session_id,
                "from_cache": False,
                "history_used": min(len(history_items), Config.HISTORY_MAX_TURNS),
                "history_size": len(history_items),
            }

            return self._finalize(result_out, session_id=session_id, qa_cache_key=qa_cache_key)

        except Exception as e:
            emissions = tracker.stop()
            result_out = {
                "answer": f"Erreur: {str(e)}",
                "sources": [],
                "carbon_emissions": emissions,
                "context_length": 0,
                "num_sources": 0,
                "threshold": threshold,
                "session_id": session_id,
                "from_cache": False,
            }
            return self._finalize(result_out, session_id=session_id, qa_cache_key=qa_cache_key)

    def _finalize(self, result_out: Dict, session_id: str, qa_cache_key: Optional[str]) -> Dict:
        # Always append to history (if enabled)
        if self.history_store is not None and session_id:
            try:
                self.history_store.append(session_id, {
                    "question": result_out.get("question") or "",  # may be empty
                    "answer": result_out.get("answer", ""),
                    "sources": result_out.get("sources", []),
                    "threshold": result_out.get("threshold"),
                    "model": Config.LLM_MODEL,
                })
            except Exception:
                pass

        # Always write QA cache (if enabled)
        if self.qa_cache is not None and qa_cache_key is not None:
            try:
                self.qa_cache.set_by_key(qa_cache_key, result_out)
            except Exception:
                pass

        return result_out


# =========================
# Output
# =========================
def print_response(result: Dict):
    print("\n" + "=" * 80)
    print("RÉPONSE")
    print("=" * 80)
    print(result.get("answer", ""))

    if result.get("sources"):
        print("\n" + "=" * 80)
        print("SOURCES UTILISÉES")
        print("=" * 80)
        for i, src in enumerate(result["sources"], 1):
            print(f"{i}. {src.get('file', 'unknown')}")
            if src.get("topic"):
                print(f"   Topic: {src['topic']}")
            if src.get("relevance") is not None:
                print(f"   Pertinence: {src['relevance']:.2%}")

    print("\n" + "=" * 80)
    print("💾 CACHE / HISTORIQUE")
    print("=" * 80)
    if "from_cache" in result:
        print("Réponse issue du QA cache :", "✅ OUI" if result["from_cache"] else "❌ NON")
    if "history_used" in result:
        print(f"Tours injectés dans le prompt : {result.get('history_used', 0)}")
    if "history_size" in result:
        print(f"Total tours stockés (session) : {result.get('history_size', 0)}")

    print("\n" + "=" * 80)
    print("IMPACT ENVIRONNEMENTAL")
    print("=" * 80)
    print(f"Émissions CO2: {result.get('carbon_emissions', 0):.6f} kg")
    if result.get("context_length"):
        print(f"Longueur contexte: {result['context_length']} caractères")
    if result.get("num_sources") is not None:
        print(f"Nombre de sources: {result['num_sources']}")
    print("=" * 80 + "\n")


# =========================
# Main (CLI)
# =========================
def main():
    import uuid
    import sys

    # -------- Session --------
    session_id = os.getenv("RAG_SESSION_ID")
    if not session_id:
        session_id = uuid.uuid4().hex[:8]

    print("=" * 80)
    print("🧠 RAG Tutor — Mode interactif")
    print(f"Session: {session_id}")
    print("Tape ta question après >> Q:")
    print("ESC / Ctrl+C / entrée vide pour quitter")
    print("=" * 80)

    # -------- Load models --------
    embedding_model = SentenceTransformer(Config.EMBEDDING_MODEL)

    chroma_client = chromadb.PersistentClient(path=str(Config.DB_DIR))
    collection = chroma_client.get_collection(name=Config.COLLECTION_NAME)

    search_cache = SearchCache(Config.SEARCH_CACHE_FILE) if Config.USE_SEARCH_CACHE else None
    qa_cache = QACache(Config.QA_CACHE_FILE) if Config.USE_QA_CACHE else None
    history_store = HistoryStore(Config.HISTORY_FILE) if Config.USE_HISTORY else None

    tutor = RAGTutor(
        collection,
        embedding_model,
        search_cache=search_cache,
        qa_cache=qa_cache,
        history_store=history_store,
    )

    # -------- Interactive loop --------
    try:
        while True:
            print("\n>> Q: ", end="", flush=True)
            question = sys.stdin.readline().strip()

            if not question:
                print("\n👋 Fin de session.")
                break

            result = tutor.answer(
                question=question,
                session_id=session_id,
                verbose=False
            )

            print("\n>> R:")
            print(result.get("answer", "").strip())

    except KeyboardInterrupt:
        print("\n\n👋 Session interrompue (Ctrl+C).")

if __name__ == "__main__":
    main()
