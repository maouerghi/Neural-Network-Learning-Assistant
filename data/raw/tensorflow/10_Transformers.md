# TensorFlow RAG Dataset - 10: Transformers et Transfer Learning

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
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Attention simple (conceptuel)
class SimpleAttention(keras.layers.Layer):
    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.query = layers.Dense(hidden_size)
        self.key = layers.Dense(hidden_size)
        self.value = layers.Dense(hidden_size)
    
    def call(self, x):
        # x: (batch, seq_len, hidden_size)
        Q = self.query(x)  # (batch, seq_len, hidden_size)
        K = self.key(x)    # (batch, seq_len, hidden_size)
        V = self.value(x)  # (batch, seq_len, hidden_size)
        
        # Scaled dot-product attention
        scores = tf.matmul(Q, tf.transpose(K, [0, 2, 1])) / tf.math.sqrt(tf.cast(self.hidden_size, tf.float32))
        # (batch, seq_len, seq_len)
        
        attention_weights = tf.nn.softmax(scores, axis=-1)
        output = tf.matmul(attention_weights, V)
        # (batch, seq_len, hidden_size)
        
        return output, attention_weights

# Multi-head attention (TensorFlow built-in)
multihead_attn = layers.MultiHeadAttention(
    num_heads=12,                # Nombre de heads
    key_dim=768 // 12,           # Dimension par head
    dropout=0.1
)

x = tf.random.normal((4, 10, 768))  # (batch, seq_len, hidden_size)
attn_output = multihead_attn(x, x)  # Self-attention
# attn_output: (4, 10, 768)
```

### Transformer Block complet

```python
class TransformerBlock(keras.layers.Layer):
    def __init__(self, hidden_size=768, num_heads=12, ff_size=3072, dropout=0.1):
        super().__init__()
        
        # Multi-head attention
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=hidden_size // num_heads,
            dropout=dropout
        )
        
        # Feed-forward network
        self.ff = keras.Sequential([
            layers.Dense(ff_size, activation='relu'),
            layers.Dense(hidden_size),
            layers.Dropout(dropout)
        ])
        
        # Layer normalization
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        
        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)
    
    def call(self, x, training=None):
        # x: (batch, seq_len, hidden_size)
        
        # Multi-head attention with residual
        attn_output = self.attention(x, x, training=training)
        attn_output = self.dropout1(attn_output, training=training)
        x = x + attn_output
        x = self.norm1(x)
        
        # Feed-forward with residual
        ff_output = self.ff(x, training=training)
        ff_output = self.dropout2(ff_output, training=training)
        x = x + ff_output
        x = self.norm2(x)
        
        return x

# Stack multiple blocks
class TransformerEncoder(keras.layers.Layer):
    def __init__(self, num_layers=12, hidden_size=768, num_heads=12):
        super().__init__()
        self.layers_list = [
            TransformerBlock(hidden_size, num_heads)
            for _ in range(num_layers)
        ]
    
    def call(self, x, training=None):
        for layer in self.layers_list:
            x = layer(x, training=training)
        return x
```

## Pré-entraînés Populaires avec TensorFlow Hub et Hugging Face

### BERT avec Keras

```python
import tensorflow_hub as hub
import tensorflow_text  # Requis pour BERT preprocessing

# Charger BERT
bert_preprocessor = hub.KerasLayer(
    "https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3"
)
bert_encoder = hub.KerasLayer(
    "https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-4_H-256_A-4/1"
)

# Input
text_input = keras.Input(shape=(), dtype=tf.string)

# Preprocess
tokenized = bert_preprocessor(text_input)

# Encode
output = bert_encoder(tokenized)

# Utiliser pooled output
pooled = output['pooled_output']  # (batch, 256)

model = keras.Model(inputs=text_input, outputs=pooled)

# Utilisation
text = "Hello, this is a test sentence"
embeddings = model(tf.constant([text]))
```

### Fine-tuning BERT pour Text Classification

```python
from transformers import TFAutoModelForSequenceClassification, AutoTokenizer

# Charger tokenizer et modèle
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
base_model = TFAutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)

# Créer dataset
def preprocess_texts(texts, labels):
    encodings = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors='tf'
    )
    
    dataset = tf.data.Dataset.from_tensor_slices((
        dict(encodings),
        labels
    ))
    
    return dataset.batch(32).prefetch(tf.data.AUTOTUNE)

# Données
train_texts = ["This is great!", "I don't like this", "Amazing performance"]
train_labels = [1, 0, 1]

train_dataset = preprocess_texts(train_texts, train_labels)

# Compiler et entraîner
base_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=2e-5),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

history = base_model.fit(
    train_dataset,
    epochs=3,
    verbose=1
)
```

### GPT-2 pour Text Generation

```python
from transformers import TFGPT2LMHeadModel, GPT2Tokenizer

# Charger GPT-2
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = TFGPT2LMHeadModel.from_pretrained("gpt2")

# Generation (inference)
prompt = "The future of AI is"
input_ids = tf.constant([tokenizer.encode(prompt)])

# Générer tokens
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
from transformers import TFViTForImageClassification, ViTImageProcessor
from PIL import Image
import requests

# Charger ViT pour classification
processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
model = TFViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224"
)

# Input: image
url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)

# Preprocessing
inputs = processor(images=image, return_tensors="tf")

# Forward
outputs = model(**inputs)
logits = outputs.logits

# Prédiction
predicted_class = tf.argmax(logits, axis=1).numpy()[0]
print(f"Predicted class: {predicted_class}")
```

## Attention Mask et Padding

```python
# MAUVAIS - Pas de masque pour padding
texts = ["Short text", "Much longer text here"]
encodings = tokenizer(texts, padding=True, return_tensors='tf')

outputs = model(**encodings)  # Padding affecte l'attention !

# BON - Attention mask automatique avec tokenizer
encodings = tokenizer(
    texts,
    padding=True,
    return_tensors='tf'
)
# attention_mask est automatiquement inclus

# Manuel attention mask
attention_mask = tf.cast(encodings['input_ids'] != tokenizer.pad_token_id, tf.float32)
outputs = model(
    input_ids=encodings['input_ids'],
    attention_mask=attention_mask
)
```

## Pattern complet: Sentiment Analysis

```python
from transformers import TFAutoModelForSequenceClassification, AutoTokenizer

# 1. Charger tokenizer et modèle
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = TFAutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)

# 2. Dataset
train_texts = [
    "This movie is amazing!",
    "Terrible film",
    "Great acting",
    "Worst movie ever"
]
train_labels = [1, 0, 1, 0]  # 1=positive, 0=negative

def create_dataset(texts, labels, batch_size=8):
    encodings = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors='tf'
    )
    
    dataset = tf.data.Dataset.from_tensor_slices((
        dict(encodings),
        labels
    ))
    
    return dataset.shuffle(len(labels)).batch(batch_size).prefetch(tf.data.AUTOTUNE)

train_dataset = create_dataset(train_texts, train_labels)

# 3. Compiler
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=2e-5),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# 4. Entraîner
history = model.fit(train_dataset, epochs=3)

# 5. Inférence
def predict_sentiment(text):
    inputs = tokenizer(text, return_tensors='tf')
    outputs = model(**inputs)
    scores = tf.nn.softmax(outputs.logits, axis=1)
    
    return {
        'negative': float(scores[0][0]),
        'positive': float(scores[0][1])
    }

result = predict_sentiment("This movie is amazing!")
print(result)
```

## Custom Transformer Layer

```python
class CustomTransformerLayer(keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super().__init__()
        
        self.att = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads
        )
        
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])
        
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)
    
    def call(self, inputs, training):
        attn_output = self.att(inputs, inputs, training=training)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

# Utiliser dans modèle
inputs = keras.Input(shape=(None, 256))  # (batch, seq_len, embed_dim)
x = CustomTransformerLayer(embed_dim=256, num_heads=4, ff_dim=1024)(inputs)
x = layers.GlobalAveragePooling1D()(x)
outputs = layers.Dense(10, activation='softmax')(x)

model = keras.Model(inputs=inputs, outputs=outputs)
```

## Pièges courants avec Transformers

### 1. Attention Mask oublié

```python
# MAUVAIS - Padding affecte l'attention
inputs = tokenizer(["Short", "Much longer text"], padding=True, return_tensors='tf')
# No attention_mask specification

outputs = model(**inputs)  # Padding words affectent le calcul !

# BON
inputs = tokenizer(["Short", "Much longer text"], padding=True, return_tensors='tf')
# attention_mask automatiquement inclus et utilisé
outputs = model(**inputs)
```

### 2. Token limit dépassé

```python
# MAUVAIS - Texte trop long
text = "Very " * 100000 + "long text"
inputs = tokenizer(text, return_tensors='tf')
# RuntimeError: input ids too long

# BON - Truncation
inputs = tokenizer(
    text,
    max_length=512,
    truncation=True,
    return_tensors='tf'
)
```

### 3. Training flag oublié

```python
# MAUVAIS - Dropout et LayerNorm mal appliqués
model.trainable = True
outputs = model(inputs, training=False)  # ✗ Erreur !

# BON
outputs = model(inputs, training=True)   # ✓ Correct
```

### 4. Device mismatch avec input_ids

```python
# MAUVAIS
model = model.to('gpu')

inputs = tokenizer(texts, return_tensors='tf')  # CPU
outputs = model(**inputs)  # Mélange CPU/GPU

# BON - TensorFlow handle automatiquement
inputs = tokenizer(texts, return_tensors='tf')
outputs = model(**inputs)
```

## Performance Tips

```python
# 1. Utiliser modèles distillés (plus rapides, moins mémoire)
model = TFAutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased"  # 40% plus rapide
)

# 2. Réduire max_length si possible
inputs = tokenizer(
    texts,
    max_length=256,  # Au lieu de 512
    truncation=True
)

# 3. Mixed precision training
policy = keras.mixed_precision.Policy('mixed_float16')
keras.mixed_precision.set_global_policy(policy)

# 4. Gradient accumulation
accumulation_steps = 4
for i, (X_batch, y_batch) in enumerate(train_dataset):
    with tf.GradientTape() as tape:
        outputs = model(X_batch, training=True)
        loss = criterion(y_batch, outputs.logits) / accumulation_steps
    
    grads = tape.gradient(loss, model.trainable_variables)
    accumulated_grads = [g + ag for g, ag in zip(grads, accumulated_grads)]
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.apply_gradients(zip(accumulated_grads, model.trainable_variables))
        accumulated_grads = [None] * len(model.trainable_variables)

# 5. Batch processing avec cache
dataset = dataset.cache().prefetch(tf.data.AUTOTUNE)
```