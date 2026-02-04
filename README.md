#  Agent IA Tuteur & IA Apprenante - Deep Learning avec Écoconception

Conception d'un système RAG pour l'assistance au développement d'IA de reconnaissance d'images, avec mesure de l'impact environnemental*

##  Vue d'ensemble

Ce projet répond à un triple objectif :

### **Partie 1 : Agent IA Tuteur (RAG)**
Développement d'un système RAG (Retrieval-Augmented Generation) spécialisé en Deep Learning (PyTorch/TensorFlow/CNN...), capable de :
- Répondre aux questions techniques sur le ML/DL
- Fournir des exemples de code
- Expliquer les concepts et détecter les erreurs
- Assister dans le développement de modèles

### **Partie 2 : IA Apprenante (Classification d'images)**
Conception d'un modèle de Deep Learning pour la classification d'images sur le dataset "Banana-Sushi" :
- **MLP (Baseline)** : Perceptron multicouche simple
- **CNN personnalisé** : Architecture convolutive sur mesure
- **Transfer Learning** : Fine-tuning de modèles pré-entraînés (ResNet, EfficientNet)

### **Partie 3 : Écoconception et Impact Environnemental**
Mesure et analyse de l'empreinte carbone avec CodeCarbon :
- Entraînement des modèles
- Inférence sur nouvelles images
- Fonctionnement du tuteur RAG

---

##  Architecture du projet

```
┌─────────────────────────────────────────────────────────┐
│                   AGENT IA TUTEUR (RAG)                 │
├─────────────────────────────────────────────────────────┤
│   Base documentaire    →   Recherche vectorielle        │
│  (Markdown, PDF)             (ChromaDB + Embeddings)    │
│                                      ↓                  │
│   LLM (Llama 3.2)      ←   Contexte + Question          │
│                                      ↓                  │
│   Réponse personnalisée +  Mesure CO2                   │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│              IA APPRENANTE (Classification)             │
├─────────────────────────────────────────────────────────┤
│   Dataset Banana-Sushi  →   Modèles entraînés           │
│                                                         │
│   MLP Baseline         →  Accuracy: XX%                 │
│   CNN Custom           →  Accuracy: XX%                 │
│   Transfer Learning    →  Accuracy: XX%                 │
│                                      ↓                  │
│  Évaluation (F1, Accuracy)                              │
└─────────────────────────────────────────────────────────┘
```

---

## Fonctionnalités

### Agent Tuteur RAG
- **Recherche sémantique** dans une base documentaire technique
- **Génération de réponses contextualisées** via LLM local (Ollama)
- **Gestion d'historique conversationnel** (mémoire des échanges)
- **Détection hors-contexte** (filtre les questions non pertinentes)
- **Cache intelligent** (optimisation des recherches)
- **Mesure carbone en temps réel** (CodeCarbon)
- **Support multi-formats** (Markdown, PDF, HTML)

### 🧠 IA Apprenante
- **3 architectures comparées** (MLP, CNN, Transfer Learning)
- **Augmentation de données** (rotation, flip, zoom)
- **Early stopping & Learning rate scheduling**
- **Évaluation complète** (Accuracy, F1-Score, Confusion Matrix)

### Écoconception
- **Tracking CO2** sur toutes les opérations
- **Rapport détaillé** (training, inference, RAG)
- **Analyse performance/sobriété**
- **Optimisations éco-responsables**

---

##  Installation

### Prérequis

- **Python** 3.12+
- **Conda** (recommandé) ou **venv**
- **Ollama** installé localement ([Installation Ollama](https://ollama.ai/))
- **Git**

### 1. Cloner le dépôt

```bash
git clone https://gitlab.com/mayssawarghi389/apprentissage.git
cd apprentissage
```

### 2. Créer l'environnement virtuel

#### Option A : Conda (recommandé)
```bash
conda create -n rag-env python=3.12
conda activate rag-env
```

#### Option B : venv
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Installer Ollama et télécharger le modèle

```bash
# Installer Ollama (si pas déjà fait)
# Linux/Mac
curl -fsSL https://ollama.ai/install.sh | sh

# Windows : télécharger depuis https://ollama.ai/download

# Télécharger le modèle Llama 3.2
ollama pull llama3.2
```

## 📖 Utilisation

### 📊 Pipeline complet (ordre recommandé)

#### **Étape 1 : Prétraitement des documents**
```bash
# Lancer le notebook de chunking
jupyter notebook notebooks/01_document_processing.ipynb
```
- Charge les documents (Markdown, PDF, HTML)
- Découpe en chunks intelligents
- Sauvegarde dans `data/chunks/chunks.json`

#### **Étape 2 : Génération des embeddings**
```bash
# Lancer le notebook d'embeddings
jupyter notebook notebooks/03_embedding.ipynb
```
- Génère les embeddings vectoriels
- Stocke dans ChromaDB (`data/chroma_db/`)
- Mesure l'empreinte carbone

#### **Étape 3 : Test du système RAG**
```bash
# Lancer le notebook RAG
jupyter notebook notebooks/04_RAG.ipynb
```
- Teste les questions/réponses
- Vérifie la pertinence des résultats
- Analyse l'historique conversationnel

#### **Étape 4 : API FastAPI (optionnel)**
```bash
# Lancer le serveur FastAPI
cd api
uvicorn app:app --reload --port 8000

# L'API sera disponible sur http://localhost:8000/docs
# Documentation interactive : http://localhost:8000/docs
```

**Endpoints disponibles :**
- `POST /ask` - Poser une question au RAG
- `GET /health` - Vérifier l'état du système
- `GET /stats` - Statistiques (CO2, nombre de requêtes)
- `POST /clear-history/{session_id}` - Effacer l'historique

#### **Étape 5 : Entraînement des modèles (IA Apprenante)**
```bash
# Lancer le notebook de classification
jupyter notebook notebooks/CNN.ipynb
```
- Entraîne MLP, CNN, Transfer Learning
- Compare les performances
- Génère les visualisations

---

## 📁 Structure du projet

```
apprentissage/
├── 📂 api/                          # API FastAPI
│   ├── app.py                      # Point d'entrée de l'API
│   └── rag_componenets.py
│
├── 📂 data/                         # Données et modèles
│   ├── chunks/                      # Documents découpés
│   │   └── chunks.json
│   ├── chroma_db/                   # Base vectorielle
│   ├── cache/                       # Cache des recherches
│   ├── carbon/                      # Rapports CodeCarbon
│   ├── history/                     # Historique conversationnel
|   ├── processed/                   # BDD traité
│   └── raw/                      
│
├── 📂 notebooks/                    # Notebooks Jupyter
│   ├── 01_document_processing.ipynb # Prétraitement
│   ├── 02_chunking.ipynb           # Découpage intelligent
│   ├── 03_embedding.ipynb          # Génération embeddings
│   ├── 04_RAG.ipynb                # Système RAG
│   └── CNN.ipynb # IA Apprenante
│
├── 📂 front/                        
│   └── index.html
│
├── .gitignore                       # Fichiers ignorés par Git
├── requirements.txt                 # Dépendances Python
└── README.md                        # Ce fichier
```