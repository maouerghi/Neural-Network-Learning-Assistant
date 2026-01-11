# TensorFlow RAG Dataset - 09: Transfer Learning

## Concept Fondamental: Transfer Learning

Transfer Learning = utiliser des modèles pré-entraînés et les adapter à nouvelles tâches. Très efficace pour :
- Données limitées
- Tâches similaires
- Réduire temps d'entraînement

### Strategies de Transfer Learning

```
                    Très peu de données     Beaucoup de données
Task similaire    →  Feature extraction    →  Fine-tuning
Task différente   →  Feature extraction    →  Fine-tuning complet
```

## Feature Extraction (Geler backbone)

Quand tu as **peu de données** ou la tâche est **très différente**:

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# 1. Charger modèle pré-entraîné
base_model = keras.applications.ResNet50(
    weights='imagenet',           # Pré-entraîné sur ImageNet
    include_top=False,            # Sans dernière couche
    input_shape=(224, 224, 3)
)

# 2. GELER tous les poids du backbone
base_model.trainable = False

# 3. Ajouter custom head
inputs = keras.Input(shape=(224, 224, 3))
x = keras.applications.resnet50.preprocess_input(inputs)
x = base_model(x, training=False)  # Pas de dropout/BatchNorm update
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation='relu')(x)
outputs = layers.Dense(10, activation='softmax')(x)

model = keras.Model(inputs=inputs, outputs=outputs)

# 4. Compiler et entraîner (fast, peu de paramètres)
model.compile(
    optimizer=keras.optimizers.SGD(learning_rate=0.01),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=20  # Converge vite
)
```

## Fine-tuning (Adapter backbone)

Quand tu as **beaucoup de données** ou la tâche est **similaire**:

```python
# 1. Charger modèle pré-entraîné
base_model = keras.applications.ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# 2. D'abord entraîner avec backbone gelé
base_model.trainable = False

inputs = keras.Input(shape=(224, 224, 3))
x = keras.applications.resnet50.preprocess_input(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
outputs = layers.Dense(10)(x)

model = keras.Model(inputs=inputs, outputs=outputs)

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
model.fit(train_dataset, validation_data=val_dataset, epochs=10)

# 3. Dégeler backbone et fine-tune avec learning rate bas
base_model.trainable = True

# Dégeler seulement derniers blocs (réduire overfitting)
for layer in base_model.layers[:-30]:  # Geler premiers 90%
    layer.trainable = False

# Recompiler avec LR bas
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),  # 100x moins qu'avant
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=10
)
```

## Learning Rates Différents par Couche

Idée: Les couches pré-entraînées devraient avoir LR plus bas:

```python
# Créer groupes de couches avec LRs différents
def create_optimizer_with_different_lrs(model):
    """
    LR layout:
    - Backbone: 1e-5 (pré-entraîné, change peu)
    - Mid layers: 1e-4
    - Head: 1e-3 (nouveau, change beaucoup)
    """
    
    backbone_params = model.layers[1].trainable_variables  # ResNet50
    mid_params = model.layers[3].trainable_variables       # Dense
    head_params = model.layers[4].trainable_variables      # Output Dense
    
    # Manuellement grouper les paramètres
    optimizer = keras.optimizers.Adam()
    
    # Très limité en TensorFlow standard
    # Alternative: utiliser custom training loop
    return optimizer

# Meilleure approche: Custom training loop
base_model = keras.applications.ResNet50(weights='imagenet', include_top=False)
base_model.trainable = True

# Créer modèle
model = keras.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu', name='mid'),
    layers.Dense(10, name='head')
])

# Custom training avec LRs différents
backbone_optimizer = keras.optimizers.Adam(learning_rate=1e-5)
mid_optimizer = keras.optimizers.Adam(learning_rate=1e-4)
head_optimizer = keras.optimizers.Adam(learning_rate=1e-3)

@tf.function
def train_step(X, y):
    with tf.GradientTape(persistent=True) as tape:
        y_pred = model(X, training=True)
        loss = keras.losses.sparse_categorical_crossentropy(y, y_pred)
        loss = tf.reduce_mean(loss)
    
    # Gradient pour chaque group
    backbone_grads = tape.gradient(loss, base_model.trainable_variables)
    mid_grads = tape.gradient(loss, model.get_layer('mid').trainable_variables)
    head_grads = tape.gradient(loss, model.get_layer('head').trainable_variables)
    
    # Apply séparément
    backbone_optimizer.apply_gradients(zip(backbone_grads, base_model.trainable_variables))
    mid_optimizer.apply_gradients(zip(mid_grads, model.get_layer('mid').trainable_variables))
    head_optimizer.apply_gradients(zip(head_grads, model.get_layer('head').trainable_variables))
    
    return loss

for epoch in range(10):
    for X_batch, y_batch in train_dataset:
        loss = train_step(X_batch, y_batch)
    print(f"Epoch {epoch}: Loss {loss:.4f}")
```

## Modèles Pré-entraînés Populaires

### Vision

```python
# Classification images
resnet50 = keras.applications.ResNet50(weights='imagenet')
vgg16 = keras.applications.VGG16(weights='imagenet')
mobilenet = keras.applications.MobileNetV2(weights='imagenet')  # Léger
efficientnet = keras.applications.EfficientNetB0(weights='imagenet')  # État de l'art

# Utilisation simple
x = tf.random.normal((1, 224, 224, 3))
features = resnet50(x, training=False)  # (1, 1000)

# Sans top classification
features_only = keras.applications.ResNet50(
    weights='imagenet',
    include_top=False
)(x)  # (1, 7, 7, 2048)
```

### NLP avec TensorFlow Hub

```python
import tensorflow_hub as hub

# BERT
bert_preprocessor = hub.KerasLayer(
    "https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3"
)
bert_encoder = hub.KerasLayer(
    "https://tfhub.dev/tensorflow/bert_en_uncased_L-12_H-768_A-12/4",
    trainable=True  # Fine-tune
)

# Universal Sentence Encoder
use_encoder = hub.KerasLayer(
    "https://tfhub.dev/google/universal-sentence-encoder/4"
)

# Utilisation
text = "Hello world"
embeddings = use_encoder(text)  # (512,)
```

## Cas pratiques complets

### 1. Image Classification avec peu de données

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Petit dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
x_train = x_train[:1000]  # Seulement 1000 exemples
y_train = y_train[:1000]

# Data augmentation agressif (peu de données)
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomTranslation(0.1, 0.1),
])

# Modèle: Feature extraction + custom head
base_model = keras.applications.MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(32, 32, 3)
)
base_model.trainable = False  # Geler

model = keras.Sequential([
    layers.Input(shape=(32, 32, 3)),
    data_augmentation,
    
    # Preprocess
    keras.applications.mobilenet_v2.preprocess_input,
    
    # Backbone (gelé)
    base_model,
    
    # Head (entraînable)
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    x_train, y_train,
    batch_size=32,
    epochs=50,
    validation_split=0.2
)
```

### 2. Text Classification avec BERT

```python
import tensorflow as tf
from tensorflow import keras
import tensorflow_text

# Charger BERT
bert_en_uncased_preprocessor = tf.keras.layers.TFOpLambda(
    tf.raw_ops.UnicodeScriptTokenizer
)

# Mieux: utiliser transformers library
from transformers import TFBertForSequenceClassification, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
base_model = TFBertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2,
    from_pt=True
)

# Dataset
texts = [
    "This is great!",
    "I don't like this",
    "Amazing movie",
    "Terrible film"
]
labels = [1, 0, 1, 0]

# Tokenize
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
)).batch(2).prefetch(tf.data.AUTOTUNE)

# Fine-tune
base_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=2e-5),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

history = base_model.fit(dataset, epochs=3)
```

### 3. Domain Adaptation avec Progressive Fine-tuning

```python
# Entraîner progressivement du début à la fin du modèle
base_model = keras.applications.ResNet50(weights='imagenet', include_top=False)

# Phase 1: Geler presque tout
for layer in base_model.layers[:-10]:
    layer.trainable = False

model = keras.Sequential([
    keras.Input(shape=(224, 224, 3)),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(10)
])

model.compile(optimizer=keras.optimizers.Adam(1e-4), loss='mse')
model.fit(train_data, epochs=5)

# Phase 2: Dégeler plus de couches
for layer in base_model.layers[:-20]:
    layer.trainable = False

model.compile(optimizer=keras.optimizers.Adam(1e-5), loss='mse')
model.fit(train_data, epochs=5)

# Phase 3: Dégeler tout
for layer in base_model.layers:
    layer.trainable = True

model.compile(optimizer=keras.optimizers.Adam(1e-6), loss='mse')
model.fit(train_data, epochs=5)
```

## Pièges courants avec Transfer Learning

### 1. Training flag oublié en fine-tuning

```python
# MAUVAIS - BatchNorm pas mis à jour
base_model.trainable = True
for layer in base_model.layers[:-10]:
    layer.trainable = False

y = model(x, training=False)  # ✗ BatchNorm statistics figes

# BON
y = model(x, training=True)   # ✓ BatchNorm s'adapte
```

### 2. Learning rate trop élevé en fine-tuning

```python
# MAUVAIS - LR trop haut détruit les poids pré-entraînés
model.compile(optimizer=keras.optimizers.Adam(lr=0.1))

# BON - LR 100-1000x plus bas que pré-entraînement
model.compile(optimizer=keras.optimizers.Adam(lr=1e-5))
```

### 3. Preprocessing incohérent

```python
# MAUVAIS - Différents preprocessing train/test
# Train
x_train = x_train / 255.0

# Test
x_test = x_test / 127.5 - 1.0  # Différent !

# BON - Cohérent avec pré-entraînement
from tensorflow.keras.applications.resnet50 import preprocess_input

x_train = preprocess_input(x_train * 255)
x_test = preprocess_input(x_test * 255)
```

### 4. Pas de dégel progressif

```python
# MAUVAIS - Tout à la fois
base_model.trainable = False
# ... entraîner ...
base_model.trainable = True
model.compile(optimizer='adam')
model.fit()  # Converge mal

# BON - Progressif
# Phase 1: Geler
base_model.trainable = False
model.compile(optimizer=keras.optimizers.Adam(1e-3))
model.fit(train_data, epochs=5)

# Phase 2: Partiellement dégeler
for layer in base_model.layers[-20:]:
    layer.trainable = True
model.compile(optimizer=keras.optimizers.Adam(1e-4))
model.fit(train_data, epochs=5)

# Phase 3: Dégeler tout
base_model.trainable = True
model.compile(optimizer=keras.optimizers.Adam(1e-5))
model.fit(train_data, epochs=10)
```

## Comparaison: Scratch vs Transfer Learning

```python
import numpy as np

# Créer petit dataset
X_train_small = np.random.randn(1000, 224, 224, 3)
y_train_small = np.random.randint(0, 10, 1000)

# Approche 1: Training from scratch
model_scratch = keras.applications.ResNet50(
    weights=None,  # Pas de pré-entraînement
    include_top=True,
    classes=10
)
model_scratch.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
history_scratch = model_scratch.fit(X_train_small, y_train_small, epochs=50)

# Approche 2: Transfer learning
model_transfer = keras.applications.ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)
model_transfer.trainable = False

model_transfer = keras.Sequential([
    keras.Input(shape=(224, 224, 3)),
    model_transfer,
    layers.GlobalAveragePooling2D(),
    layers.Dense(10)
])
model_transfer.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
history_transfer = model_transfer.fit(X_train_small, y_train_small, epochs=50)

# Transfer learning généralement bien meilleur avec peu de données !
print(f"Scratch final loss: {history_scratch.history['loss'][-1]:.4f}")
print(f"Transfer final loss: {history_transfer.history['loss'][-1]:.4f}")
```