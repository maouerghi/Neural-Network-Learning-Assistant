# PyTorch RAG Dataset - 10: Transfer Learning

## Transformers: Architecture Révolutionnaire

Les Transformers (Attention Is All You Need, 2017) ont révolutionné NLP et vision.

### Architecture de base

```
Input → Embedding → Positional Encoding
                    ↓
              Transformer Block
              (Multi-Head Attention + FFN)
              (x layers)
                    ↓
              Output → Classification/Generation
```

### Self-Attention Multi-Head

```python
import torch
import torch.nn as nn

# Attention simple (conceptuel)
class SimpleAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
    
    def forward(self, x):
        # x: (batch, seq_len, hidden_size)
        Q = self.query(x)  # (batch, seq_len, hidden_size)
        K = self.key(x)    # (batch, seq_len, hidden_size)
        V = self.value(x)  # (batch, seq_len, hidden_size)
        
        # Scaled dot-product attention
        scores = torch.bmm(Q, K.transpose(1, 2)) / (self.hidden_size ** 0.5)
        # (batch, seq_len, seq_len)
        
        attention_weights = torch.softmax(scores, dim=-1)
        output = torch.bmm(attention_weights, V)
        # (batch, seq_len, hidden_size)
        
        return output, attention_weights

# Multi-head attention (PyTorch built-in)
multihead_attn = nn.MultiheadAttention(
    embed_dim=768,      # Dimension du modèle
    num_heads=12,       # Nombre de heads (768 / 12 = 64 par head)
    batch_first=True
)

x = torch.randn(4, 10, 768)  # (batch, seq_len, hidden_size)
attn_output, attn_weights = multihead_attn(x, x, x)  # Self-attention
# attn_output: (4, 10, 768)
# attn_weights: (4, 12, 10, 10) - par head
```

### Transformer Block complet

```python
class TransformerBlock(nn.Module):
    def __init__(self, hidden_size=768, num_heads=12, ff_size=3072, dropout=0.1):
        super().__init__()
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Feed-forward network
        self.ff = nn.Sequential(
            nn.Linear(hidden_size, ff_size),
            nn.GELU(),
            nn.Linear(ff_size, hidden_size),
            nn.Dropout(dropout)
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        # x: (batch, seq_len, hidden_size)
        
        # Multi-head attention with residual
        attn_output, _ = self.attention(x, x, x, attn_mask=mask)
        x = x + self.dropout(attn_output)
        x = self.norm1(x)
        
        # Feed-forward with residual
        ff_output = self.ff(x)
        x = x + self.dropout(ff_output)
        x = self.norm2(x)
        
        return x

# Stack multiple blocks
class TransformerEncoder(nn.Module):
    def __init__(self, num_layers=12, hidden_size=768, num_heads=12):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(hidden_size, num_heads)
            for _ in range(num_layers)
        ])
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
```

## Pré-entraînés Populaires avec Hugging Face

### BERT (Bidirectional Encoder Representations)

```python
from transformers import AutoTokenizer, AutoModel
import torch

# Charger BERT
model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

# Input: texte brut
text = "Hello, this is a test sentence"

# Tokenization
inputs = tokenizer(text, return_tensors="pt", padding=True)
# inputs: {'input_ids': ..., 'attention_mask': ...}

# Forward pass
with torch.no_grad():
    outputs = model(**inputs)
    
# Outputs
last_hidden_state = outputs.last_hidden_state  # (1, seq_len, 768)
pooled_output = outputs.pooler_output          # (1, 768) - [CLS] token
```

### Fine-tuning BERT pour Text Classification

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader, Dataset

class TextClassificationDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(label)
        }

# Dataset
train_texts = ["This is great!", "I don't like this"]
train_labels = [1, 0]

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
dataset = TextClassificationDataset(train_texts, train_labels, tokenizer)

# Model
model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2
)

# Optimizer avec different learning rates
optimizer = torch.optim.AdamW([
    {'params': model.bert.parameters(), 'lr': 1e-5},      # Backbone
    {'params': model.classifier.parameters(), 'lr': 1e-3}  # Head
])

# Training
model.train()
for epoch in range(3):
    for batch in DataLoader(dataset, batch_size=8):
        # Forward
        outputs = model(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            labels=batch['labels']
        )
        
        loss = outputs.loss
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping (important pour transformers)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        print(f"Loss: {loss.item():.4f}")
```

### GPT-2 pour Text Generation

```python
from transformers import GPT2Tokenizer, GPT2LMHeadModel

# Charger GPT-2
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")

# Generation (inference)
prompt = "The future of AI is"
input_ids = tokenizer.encode(prompt, return_tensors="pt")

# Générer 50 tokens
output_ids = model.generate(
    input_ids,
    max_length=50,
    temperature=0.7,       # Contrôle la créativité
    top_p=0.9,            # Nucleus sampling
    do_sample=True        # Sampling vs greedy
)

# Décoder
generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
print(generated_text)
```

### Vision Transformers (ViT)

```python
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import requests

# Charger ViT pour classification
processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
model = AutoModelForImageClassification.from_pretrained(
    "google/vit-base-patch16-224"
)

# Input: image
url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)

# Preprocessing
inputs = processor(images=image, return_tensors="pt")

# Forward
with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits

# Prédiction
predicted_class = logits.argmax(-1).item()
print(f"Predicted class: {predicted_class}")
```

## Pièges courants avec Transformers

### 1. Attention Mask oublié

```python
# MAUVAIS - Pas de masque pour padding
inputs = tokenizer(["Short text", "Much longer text here"], 
                  padding=True, return_tensors='pt')
# Padding tokens s'ajoutent mais ne sont pas maskés !

outputs = model(**inputs)  # Padding affecte l'attention

# BON
inputs = tokenizer(
    ["Short text", "Much longer text here"],
    padding=True,
    return_tensors='pt'
)
# attention_mask est automatiquement inclus et utilisé
outputs = model(**inputs)
```

### 2. Batch normalization en eval mode

```python
# MAUVAIS - Évaluer en train mode
model.train()
predictions = model(test_data)  # Dropout actif, BatchNorm uses batch stats

# BON
model.eval()
with torch.no_grad():
    predictions = model(test_data)
```

### 3. Token limit dépassé

```python
# MAUVAIS - Texte trop long
text = "Very " * 10000 + "long text"
inputs = tokenizer(text, return_tensors='pt')
# RuntimeError: input ids too long

# BON - Truncation
inputs = tokenizer(
    text,
    max_length=512,
    truncation=True,
    return_tensors='pt'
)
```

### 4. Device mismatch avec batches

```python
# MAUVAIS
model = model.to('cuda')
for batch in loader:
    inputs = batch['input_ids']  # Sur CPU !
    outputs = model(inputs)  # RuntimeError

# BON
model = model.to('cuda')
for batch in loader:
    batch = {k: v.to('cuda') for k, v in batch.items()}
    outputs = model(**batch)
```

## Pratique: Pipeline complet pour Sentiment Analysis

```python
from transformers import pipeline

# Option 1: Utiliser la pipeline (highest-level API)
classifier = pipeline("sentiment-analysis", 
                     model="distilbert-base-uncased-finetuned-sst-2-english")

result = classifier("I love this movie!")
print(result)  # [{'label': 'POSITIVE', 'score': 0.9999}]

# Option 2: Fine-tuning personnalisé
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn

class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.encodings = tokenizer(
            texts, 
            truncation=True, 
            padding=True, 
            max_length=max_length,
            return_tensors='pt'
        )
        self.labels = torch.tensor(labels)
    
    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = self.labels[idx]
        return item
    
    def __len__(self):
        return len(self.labels)

# Données
texts = ["Great movie!", "Terrible film", "Amazing performance"]
labels = [1, 0, 1]  # 1=positive, 0=negative

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", 
    num_labels=2
)

dataset = SentimentDataset(texts, labels, tokenizer)
loader = DataLoader(dataset, batch_size=2)

# Fine-tuning
model.to('cuda')
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

model.train()
for epoch in range(3):
    for batch in loader:
        optimizer.zero_grad()
        
        batch = {k: v.to('cuda') for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        
        loss.backward()
        optimizer.step()
        
        print(f"Loss: {loss.item():.4f}")
```

## Performance Tips

```python
# 1. Utiliser modèles distillés (plus rapides, moins mémoire)
model = AutoModel.from_pretrained("distilbert-base-uncased")  # 40% plus rapide

# 2. Réduire max_length si possible
inputs = tokenizer(texts, max_length=256, truncation=True)  # Au lieu de 512

# 3. Mixed precision training
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()
for batch in loader:
    with autocast():
        outputs = model(**batch)
        loss = outputs.loss
    
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    scaler.step(optimizer)
    scaler.update()

# 4. Gradient accumulation
accumulation_steps = 4
for i, batch in enumerate(loader):
    outputs = model(**batch)
    loss = outputs.loss / accumulation_steps
    
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```