# api/rag_components.py
"""
Standalone RAG components module
This replaces the notebook loading approach with direct imports
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional
import json
import hashlib
from datetime import datetime

# Setup paths
API_DIR = Path(__file__).parent
PROJECT_ROOT = API_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Change to project root for relative path resolution
os.chdir(PROJECT_ROOT)

import chromadb
from sentence_transformers import SentenceTransformer
import numpy as np

# =============================================================================
# Configuration
# =============================================================================

class Config:
    # Chemins
    DB_DIR = PROJECT_ROOT / "data" / "chroma_db"            
    CARBON_DIR = PROJECT_ROOT / "data" / "carbon"              
    CACHE_DIR = PROJECT_ROOT / "data" / "cache"              
    
    # Modèles
    EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
    LLM_MODEL = "llama3.2"
    
    # Recherche
    N_RESULTS_DEFAULT = 5
    MAX_RESULTS = 10
        
    MIN_TOP_SCORE = 0.4        # ← 0.5 → 0.4
    MIN_RELEVANT_DOCS = 1      # ← 2 → 1  
    MIN_RELEVANCE_SCORE = 0.3  # ← 0.4 → 0.3
    
    # Contexte
    MAX_CONTEXT_CHARS = 8000
    
    # Cache
    USE_SEARCH_CACHE = True
    SEARCH_CACHE_FILE = CACHE_DIR / "search_cache.json"
    
    # ChromaDB
    COLLECTION_NAME = "rag_documents"

    # Historique
    USE_HISTORY = True
    HISTORY_FILE = PROJECT_ROOT / "data" / "cache" / "conversation_history.jsonl"


Config.CARBON_DIR.mkdir(parents=True, exist_ok=True)
Config.CACHE_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Prompts
# =============================================================================

SYSTEM_PROMPT = """Tu es un assistant spécialisé en Deep Learning et PyTorch.

TES DOMAINES D'EXPERTISE :
- PyTorch, TensorFlow, scikit-learn
- Réseaux de neurones (CNN, RNN, Transformers, Autoencoders)
- Transfer Learning et Fine-tuning
- Métriques et évaluation de modèles
- Optimisation et bonnes pratiques
- Mesure d'impact environnemental (CodeCarbon)

TES RÈGLES STRICTES :
1. Tu DOIS te baser UNIQUEMENT sur le contexte documentaire fourni
2. Si le contexte ne permet pas de répondre, tu DOIS le dire explicitement
3. N'invente JAMAIS d'informations qui ne sont pas dans le contexte
4. Sois précis, concis et pédagogique
5. Fournis du code seulement si demandé explicitement
6. Ne commence JAMAIS par des phrases comme 'Ce qui suit est...', 
   'Cela signifie que...', 'Voici une réponse...'
7. Réponds DIRECTEMENT à la question

INTERDICTIONS ABSOLUES :
- PAS de phrases d'introduction génériques
- PAS d'inventions ou d'extrapolations"

RÈGLES POUR L'HISTORIQUE DE CONVERSATION :
- Si l'utilisateur dit "ce modèle", "cette architecture", "celui-ci", etc., 
  il fait référence au DERNIER sujet mentionné dans l'historique
- Relis ATTENTIVEMENT l'historique avant de répondre
- NE change PAS de sujet sans raison
- Si tu n'es pas sûr du référent, mentionne le sujet que tu assumes

"""

OUT_OF_CONTEXT_MESSAGE = """Je suis désolé, mais je suis un assistant spécialisé en Deep Learning et développement avec PyTorch.

Votre question porte sur un sujet qui n'est pas dans mon domaine d'expertise (Deep Learning, PyTorch, réseaux de neurones, etc.).

Je peux vous aider avec des questions sur :
- PyTorch et les frameworks de Deep Learning
- Les architectures de réseaux de neurones (CNN, RNN, Transformers, etc.)
- L'entraînement et l'optimisation de modèles
- Le transfer learning
- Les bonnes pratiques en ML/DL
- La mesure d'impact environnemental avec CodeCarbon

N'hésitez pas à me poser une question dans ces domaines !
"""

def build_user_prompt_with_context(question: str, context: str) -> str:
    """Prompt quand on a un contexte pertinent"""
    return f"""DOCUMENTATION DISPONIBLE :
---
{context}
---

EXEMPLES DE BONNES RÉPONSES (à suivre EXACTEMENT) :

Exemple 1:
Question: "C'est quoi un CNN ?"
Réponse: "Un CNN (Convolutional Neural Network) est un type de réseau de neurones spécialisé dans le traitement d'images. Il utilise des couches convolutives (Conv2d) pour extraire des caractéristiques locales, des couches de pooling pour réduire la dimensionnalité, et des couches fully-connected pour la classification."

Exemple 2:
Question: "Comment créer un CNN en PyTorch ?"
Réponse: "En PyTorch, vous créez un CNN en utilisant nn.Conv2d pour les convolutions, nn.MaxPool2d pour le pooling, et nn.Linear pour les couches finales. Exemple de code : [code de la documentation]"


QUESTION : {question}

INSTRUCTIONS :
- Réponds UNIQUEMENT en te basant sur la documentation ci-dessus
- Si la documentation ne contient pas l'information, dis-le clairement
- Sois précis et concis
- Fournis des exemples de code si c'est pertinent pour la question

RÉPONSE :"""

HALLUCINATION_PATTERNS = [
    "ce qui suit est",
    "ce qui suit:",
    "cela signifie que",
    "ce que je propose",
    "je propose",
    "voici une réponse",
    "voici un résumé",
    "voici ce que",
    "je vais vous expliquer",
    "permettez-moi de",
    "en général",
    "typiquement",
    "habituellement",
    "généralement parlant",
    "généralement,",
    "il s'agit d'un",
    "la particularité",
]

def clean_response(response: str) -> str:
    """
    Nettoie la réponse pour enlever les phrases d'introduction génériques
    qui indiquent souvent des hallucinations
    """
    if not response:
        return response
    
    # Convert to lowercase for checking
    response_lower = response.lower().strip()
    
    # Check for hallucination patterns at the start
    for pattern in HALLUCINATION_PATTERNS:
        if response_lower.startswith(pattern):
            # Try to find the actual content after the first sentence or colon
            # Split by ': ' first (for patterns like "Ce qui suit: ...")
            if ': ' in response:
                parts = response.split(': ', 1)
                if len(parts) > 1:
                    return parts[1].strip()
            
            # Then try splitting by sentences
            sentences = response.split('. ')
            if len(sentences) > 1:
                # Skip the first generic sentence
                return '. '.join(sentences[1:]).strip()
    
    # Also check for these patterns anywhere in first sentence
    first_sentence = response.split('.')[0].lower()
    for pattern in HALLUCINATION_PATTERNS[:10]:  # Check most common ones
        if pattern in first_sentence:
            sentences = response.split('. ')
            if len(sentences) > 1:
                return '. '.join(sentences[1:]).strip()
    
    return response.strip()

# =============================================================================
# Search Cache
# =============================================================================

class SearchCache:
    """Cache pour les résultats de recherche"""
    
    def __init__(self, cache_file: Path):
        self.cache_file = cache_file
        self.cache = self._load()
    
    def _load(self) -> Dict:
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except:
                return {}
        return {}
    
    def _save(self):
        with open(self.cache_file, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, ensure_ascii=False, indent=2)
    
    def _hash_query(self, query: str, params: Dict) -> str:
        key_str = f"{query}_{json.dumps(params, sort_keys=True)}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def get(self, query: str, params: Dict) -> Optional[List]:
        key = self._hash_query(query, params)
        return self.cache.get(key)
    
    def set(self, query: str, params: Dict, results: List):
        key = self._hash_query(query, params)
        self.cache[key] = results
        self._save()
    
    def __len__(self):
        return len(self.cache)
    
# =============================================================================
# Relevance Checker
# =============================================================================

class RelevanceChecker:
    """Vérifie si une question est pertinente pour notre domaine"""
    
    def __init__(self, embedding_model, collection):
        self.embedding_model = embedding_model
        self.collection = collection
    # =============================================================================
    # Normalize the Query 
    # =============================================================================

    def _normalize_query(self, question: str) -> str:
        """
        Normalize query for better matching:
        - Convert common acronyms to uppercase
        - Preserve the rest of the text
        """
        import re
        acronyms = [
            'cnn', 'rnn', 'lstm', 'gru', 'gan', 'vae', 'bert', 'gpt',
            'mlp', 'dnn', 'fcn', 'yolo', 'ssd', 'resnet', 'vgg',
            'adam', 'sgd', 'rmsprop', 'api', 'gpu', 'cpu', 'tpu',
            'nlp', 'cv', 'ml', 'dl', 'ai', 'rl', 'mae', 'mse',
            'relu', 'elu', 'selu', 'gelu', 'tanh', 'bn', 'ln'
        ]
        
        normalized = question
        for acronym in acronyms:
            pattern = r'\b' + acronym + r'\b'
            normalized = re.sub(pattern, acronym.upper(), normalized, flags=re.IGNORECASE)
        
        return normalized
    
    def check_relevance(self, question: str, n_results: int = 5) -> Dict:
        """
        Vérifie si la question est pertinente pour notre base de connaissances
        
        Returns:
            Dict avec:
            - is_relevant: bool
            - top_score: float (meilleur score de similarité)
            - relevant_count: int (nombre de docs pertinents)
            - reason: str (raison du rejet si non pertinent)
        """
         # Normalize the query first
        normalized_question = self._normalize_query(question)
        # Embed la question
        query_embedding = self.embedding_model.encode([normalized_question])[0].tolist()
        
        # Recherche
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        
        if not results['distances'] or not results['distances'][0]:
            return {
                "is_relevant": False,
                "top_score": 0.0,
                "relevant_count": 0,
                "reason": "Aucun document trouvé"
            }
        
        # Convertir distances en scores de similarité (1 - distance)
        distances = results['distances'][0]
        similarity_scores = [1 - d for d in distances]
        
        top_score = similarity_scores[0]
        relevant_count = sum(1 for s in similarity_scores if s >= Config.MIN_RELEVANCE_SCORE)
        
        # Critères de pertinence
        if top_score < Config.MIN_TOP_SCORE:
            return {
                "is_relevant": False,
                "top_score": top_score,
                "relevant_count": relevant_count,
                "reason": f"Score de similarité trop faible ({top_score:.2f} < {Config.MIN_TOP_SCORE})"
            }
        
        if relevant_count < Config.MIN_RELEVANT_DOCS:
            return {
                "is_relevant": False,
                "top_score": top_score,
                "relevant_count": relevant_count,
                "reason": f"Pas assez de documents pertinents ({relevant_count} < {Config.MIN_RELEVANT_DOCS})"
            }
        
        return {
            "is_relevant": True,
            "top_score": top_score,
            "relevant_count": relevant_count,
            "reason": "Question pertinente"
        }

# =============================================================================
# Advanced Search
# =============================================================================

class AdvancedSearch:
    """Système de recherche avec filtrage et groupement"""
    
    def __init__(self, collection, embedding_model, cache=None):
        self.collection = collection
        self.embedding_model = embedding_model
        self.cache = cache
    
    def search(
        self,
        question: str,
        n_results: int = Config.N_RESULTS_DEFAULT,
        filter_by: Optional[Dict] = None,
        min_score: float = Config.MIN_RELEVANCE_SCORE,
        group_by_source: bool = False
    ) -> Dict:
        """
        Recherche avancée avec cache et filtrage
        
        Returns:
            Dict avec chunks, métadonnées et statistiques
        """
        # Vérifier le cache
        cache_params = {"n_results": n_results, "filter": filter_by}
        if self.cache:
            cached = self.cache.get(question, cache_params)
            if cached:
                return cached
        
        # Embed la question
        query_embedding = self.embedding_model.encode([question])[0].tolist()
        
        # Paramètres de recherche
        search_kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results * 2, Config.MAX_RESULTS)
        }
        
        if filter_by:
            search_kwargs["where"] = filter_by
        
        # Recherche
        results = self.collection.query(**search_kwargs)
        
        # Extraction et filtrage
        chunks = []
        if results['documents'] and results['documents'][0]:
            for i, (doc, meta, dist) in enumerate(zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0]
            )):
                score = 1 - dist
                
                # Filtrer par score minimum
                if score < min_score:
                    continue
                
                chunks.append({
                    "content": doc,
                    "metadata": meta,
                    "score": score,
                    "rank": i
                })
                
                if len(chunks) >= n_results:
                    break
        
        result = {
            "chunks": chunks,
            "total_found": len(chunks),
            "query": question
        }
        
        # Mettre en cache
        if self.cache:
            self.cache.set(question, cache_params, result)
        
        return result

# =============================================================================
# Initialize components
# =============================================================================

print("🔧 Initializing RAG components...")

# Load embedding model
print(f"🤖 Loading embedding model: {Config.EMBEDDING_MODEL}")
embedding_model = SentenceTransformer(Config.EMBEDDING_MODEL)
print("✅ Embedding model loaded")

# Connect to ChromaDB
print(f"🗄️  Connecting to ChromaDB: {Config.DB_DIR}")
chroma_client = chromadb.PersistentClient(path=str(Config.DB_DIR))
collection = chroma_client.get_collection(name=Config.COLLECTION_NAME)
print(f"✅ Collection '{Config.COLLECTION_NAME}' loaded: {collection.count()} documents")

# Initialize cache
search_cache = None
if Config.USE_SEARCH_CACHE:
    search_cache = SearchCache(Config.SEARCH_CACHE_FILE)
    print(f"💾 Search cache: {len(search_cache)} queries cached")

# Initialize relevance checker
print("🔍 Initializing relevance checker...")
relevance_checker = RelevanceChecker(embedding_model, collection)
print("✅ Relevance checker initialized")

# Initialize advanced search
print("🔎 Initializing advanced search...")
advanced_search = AdvancedSearch(collection, embedding_model, search_cache)
print("✅ Advanced search initialized")

print("✅ All RAG components ready!")


# =============================================================================
# Conversation History Management
# =============================================================================

class HistoryStore:
    """Historique append-only (json lines) avec session_id"""

    def __init__(self, history_file: Path):
        self.history_file = history_file
        self.history_file.parent.mkdir(parents=True, exist_ok=True)

    def append(self, session_id: str, item: Dict):
        item = dict(item)
        item["session_id"] = session_id
        item.setdefault("timestamp", datetime.utcnow().isoformat())
        with open(self.history_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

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


history_store = None
if Config.USE_HISTORY:
    history_store = HistoryStore(Config.HISTORY_FILE)
    print(f"Historique: {history_store.count_lines()} échanges enregistrés (toutes sessions)")

from collections import deque
from typing import Dict, List, Optional
from datetime import datetime

class ConversationManager:
    """Gère l'historique de conversation par session"""
    
    def __init__(self, max_history: int = 5):
        self.sessions = {}  # session_id -> deque of messages
        self.max_history = max_history
    
    def get_or_create_session(self, session_id: str) -> deque:
        if session_id not in self.sessions:
            self.sessions[session_id] = deque(maxlen=self.max_history)
        return self.sessions[session_id]
    
    def add_exchange(self, session_id: str, question: str, answer: str):
        """Ajoute un échange question-réponse à l'historique"""
        history = self.get_or_create_session(session_id)
        history.append({
            "question": question,
            "answer": answer,
            "timestamp": datetime.utcnow().isoformat()
        })
    
    def get_history(self, session_id: str) -> List[Dict]:
        """Récupère l'historique d'une session"""
        if session_id not in self.sessions:
            return []
        return list(self.sessions[session_id])
    
    def format_history(self, session_id: str) -> str:
        """Formate l'historique pour inclusion dans le prompt"""
        history = self.get_history(session_id)
        if not history:
            return ""
        
        formatted = "\n\n[Historique de la conversation]\n"
        for exchange in history[-3:]:  # Garder seulement les 3 derniers
            # Handle both message formats
            if 'question' in exchange:
                # Format from add_exchange: {'question': ..., 'answer': ...}
                formatted += f"Q: {exchange['question']}\n"
                formatted += f"R: {exchange['answer'][:200]}...\n\n"
            elif 'role' in exchange:
                # Format from SESSIONS: {'role': 'user'/'assistant', 'content': ...}
                if exchange['role'] == 'user':
                    formatted += f"Q: {exchange['content']}\n"
                elif exchange['role'] == 'assistant':
                    formatted += f"R: {exchange['content'][:200]}...\n\n"
        return formatted

# Initialiser le gestionnaire de conversations
conversation_manager = ConversationManager(max_history=10)
print("✅ ConversationManager initialisé")




# Initialize history components
history_store = None
conversation_manager = None

if Config.USE_HISTORY:
    history_store = HistoryStore(Config.HISTORY_FILE)
    print(f"📝 HistoryStore initialized: {history_store.count_lines()} exchanges stored")

conversation_manager = ConversationManager(max_history=10)
print("💬 ConversationManager initialized")
