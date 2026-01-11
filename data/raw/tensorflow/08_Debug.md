# TensorFlow RAG Dataset - 08: Debugging et Best Practices

## Debugging: Problèmes courants et solutions

### 1. CUDA Out Of Memory (OOM)

```python
import tensorflow as tf

# DIAGNOSTIC: Identifier le problème
gpus = tf.config.list_physical_devices('GPU')
print(f"GPUs available: {len(gpus)}")

# Vérifier mémoire utilisée
for gpu in gpus:
    print(f"GPU: {gpu}")

# Solutions (par ordre)

# A. Réduire batch_size
batch_size = 64  # Essayer 32, 16, 8

# B. Réduire model size
model = keras.Sequential([
    keras.layers.Dense(128, activation='relu'),  # Au lieu de 512
    keras.layers.Dense(10)
])

# C. Mixed precision training (float16)
policy = tf.keras.mixed_precision.Policy('mixed_float16')
tf.keras.mixed_precision.set_global_policy(policy)

model = keras.Sequential([
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(10, dtype='float32')  # Output en float32
])

# D. Gradient checkpointing (réduit memory au coût de compute)
# Manuellement refaire forward pass pendant backward
# Plus complexe en TF, souvent pas nécessaire

# E. Empty cache
gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.reset_memory_stats(gpu)
```

### 2. NaN ou Inf dans Loss

```python
# DIAGNOSTIC
print(tf.math.is_nan(loss))  # True/False
print(tf.math.is_inf(loss))  # True/False

# Solutions

# A. Learning rate trop élevé
optimizer = keras.optimizers.Adam(learning_rate=1e-5)  # Réduire

# B. Données non normalisées
x = (x - tf.reduce_mean(x)) / (tf.math.reduce_std(x) + 1e-8)

# C. Gradient explosion
optimizer.clipnorm = 1.0  # Clipping automatique

# D. Vérifier les poids initiaux
def init_weights(layer):
    if isinstance(layer, keras.layers.Dense):
        layer.kernel.assign(tf.keras.initializers.GlorotUniform()(layer.kernel.shape))
        if layer.bias is not None:
            layer.bias.assign(tf.zeros(layer.bias.shape))

model.apply(init_weights)

# E. Utiliser dtype float64 pour debugging (lent mais plus stable)
policy = tf.keras.mixed_precision.Policy('float64')
tf.keras.mixed_precision.set_global_policy(policy)
```

### 3. Gradient None ou Mismatch

```python
# Problème: Certains paramètres n'ont pas gradients

# DIAGNOSTIC
for var in model.trainable_variables:
    print(f"{var.name}: {var.dtype}, requires_grad: {True}")

# Causes et solutions

# A. Variable pas tracking des opérations
# MAUVAIS
weight = tf.constant([[1.0, 2.0], [3.0, 4.0]])
y = x @ weight  # weight est constant, pas de gradient

# BON
weight = tf.Variable([[1.0, 2.0], [3.0, 4.0]])
y = x @ weight  # Variable, gradient OK

# B. backward pas appelé / gradient pas calculé
# MAUVAIS
with tf.GradientTape() as tape:
    y = model(x, training=True)
    loss = criterion(y, target)
# Gradients jamais calculés !

# BON
with tf.GradientTape() as tape:
    y = model(x, training=True)
    loss = criterion(y, target)

grads = tape.gradient(loss, model.trainable_variables)
optimizer.apply_gradients(zip(grads, model.trainable_variables))

# C. Couches pas enregistrées comme trainable_variables
# MAUVAIS
class BadNet(keras.Model):
    def __init__(self):
        super().__init__()
        self.w = tf.Variable(...)  # Pas automatiquement tracké
    
    def call(self, x):
        return x @ self.w

# BON
class GoodNet(keras.Model):
    def __init__(self):
        super().__init__()
        self.dense = keras.layers.Dense(10)
    
    def call(self, x):
        return self.dense(x)
```

### 4. Device Mismatch (CPU vs GPU)

```python
# MAUVAIS
model = model.to('gpu')  # TensorFlow place automatiquement

with tf.device('/GPU:0'):
    x = tf.random.normal((4, 10))  # GPU
    y = model(x)

# Mélange CPU et GPU dans modèle

# BON
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Limiter memory growth
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except:
        pass

# Tensors vont où le modèle est
x = tf.random.normal((4, 10))  # Automatiquement où il faut
y = model(x)

# Debugging device placement
@tf.function
def check_devices():
    with tf.device('/device:GPU:0'):
        a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        b = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    c = tf.matmul(a, b)
    print(c.device)
```

## Debugging avancé

### Tensor Hooks via @tf.function inspection

```python
# Inspecter values pendant execution
def train_step_debug(X_batch, y_batch):
    with tf.GradientTape() as tape:
        y_pred = model(X_batch, training=True)
        
        # Inspecter activations
        print(f"Predictions min: {tf.reduce_min(y_pred)}, max: {tf.reduce_max(y_pred)}")
        
        loss = criterion(y_pred, y_batch)
        print(f"Loss: {loss}")
    
    grads = tape.gradient(loss, model.trainable_variables)
    
    # Inspecter gradients
    for grad in grads:
        if grad is not None:
            print(f"Gradient mean: {tf.reduce_mean(tf.abs(grad))}")
    
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss

# Attention: Debugging ralentit beaucoup !
```

### Gradient magnitude checking

```python
@tf.function
def train_step_with_grad_check(X_batch, y_batch):
    with tf.GradientTape() as tape:
        y_pred = model(X_batch, training=True)
        loss = criterion(y_pred, y_batch)
    
    grads = tape.gradient(loss, model.trainable_variables)
    
    # Vérifier magnitudes
    grad_norm = tf.sqrt(sum([tf.reduce_sum(g ** 2) for g in grads if g is not None]))
    
    # Gradient explosion check
    if tf.math.is_nan(grad_norm) or grad_norm > 1000:
        print(f"WARNING: Large gradients {grad_norm}")
        return loss
    
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss
```

### Overfitting Check

```python
# Simple sanity check
model.compile(optimizer='adam', loss='mse')

# Overfit sur petit batch
small_batch = next(iter(train_dataset))
X_small, y_small = small_batch

losses = []
for _ in range(100):
    loss = model.train_on_batch(X_small, y_small)
    losses.append(loss)

print(f"Initial loss: {losses[0]:.4f}, Final loss: {losses[-1]:.4f}")

# Loss devrait diminuer drastiquement (overfit)
# Si pas, il y a un bug
if losses[-1] > losses[0] * 0.5:
    print("WARNING: Model can't overfit on small batch!")
```

## Best Practices

### 1. Structure de Projet

```
project/
├── data/
│   ├── raw/
│   ├── processed/
│   └── download.py
├── models/
│   ├── __init__.py
│   ├── cnn.py
│   ├── transformer.py
│   └── utils.py
├── training/
│   ├── __init__.py
│   ├── trainer.py
│   └── callbacks.py
├── notebooks/
│   └── exploratory.ipynb
├── configs/
│   ├── default.yaml
│   └── training.yaml
├── train.py
├── evaluate.py
├── requirements.txt
└── README.md
```

### 2. Configuration Management

```yaml
# config.yaml
model:
  type: "ResNet50"
  pretrained: true
  hidden_size: 128

training:
  batch_size: 32
  learning_rate: 0.001
  num_epochs: 100
  optimizer: "Adam"

data:
  path: "./data"
  train_split: 0.8
  val_split: 0.1
```

```python
# train.py
import yaml
import tensorflow as tf

with open('configs/training.yaml') as f:
    config = yaml.safe_load(f)

batch_size = config['training']['batch_size']
learning_rate = config['training']['learning_rate']
```

### 3. Checkpoint et Resume Training

```python
def save_checkpoint(model, optimizer, epoch, metrics, path):
    checkpoint = {
        'epoch': epoch,
        'model_weights': [w.numpy() for w in model.weights],
        'optimizer_weights': optimizer.get_weights(),
        'metrics': metrics,
    }
    tf.saved_model.save(model, path)  # Ou pickle checkpoint

def load_checkpoint(model, optimizer, path):
    model = tf.keras.models.load_model(path)
    # optimizer.set_weights(...)  # Complexe, souvent skip
    return model

# Utilisation avec callback
checkpoint = keras.callbacks.ModelCheckpoint(
    'checkpoint_{epoch:02d}.keras',
    monitor='val_loss',
    save_best_only=True,
    save_weights_only=False
)

model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=100,
    callbacks=[checkpoint]
)
```

### 4. Logging avec TensorBoard

```python
from tensorflow.tensorboard.plugins import projector

# Créer log directory
log_dir = 'logs'

# Callback TensorBoard
tensorboard_callback = keras.callbacks.TensorBoard(
    log_dir=log_dir,
    histogram_freq=1,           # Log histogram de weights
    write_graph=True            # Visualize graph
)

model.compile(optimizer='adam', loss='mse')

model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=10,
    callbacks=[tensorboard_callback]
)

# Lancer TensorBoard
# tensorboard --logdir=logs
```

### 5. Reproductibilité

```python
import random
import numpy as np
import tensorflow as tf

def seed_everything(seed=42):
    """Set all seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    
    # Pour cuDNN (CUDA)
    tf.config.experimental.enable_op_determinism()

seed_everything(42)

# Maintenant tous les résultats sont reproductibles
```

### 6. Profiling Performance

```python
# Simple profiling
from tensorflow.python.profiler import profiler_v2, trace

def train_step():
    with tf.GradientTape() as tape:
        y = model(X, training=True)
        loss = criterion(y, y_true)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))

# Profile pour understand bottleneck
with tf.profiler.experimental.Profile('logdir'):
    for _ in range(100):
        train_step()

# Visualiser: 
# tensorboard --logdir=logdir

# Ou avec context manager
tf.profiler.experimental.start('logdir')
for _ in range(100):
    train_step()
tf.profiler.experimental.stop()
```

### 7. Learning curves visualization

```python
import matplotlib.pyplot as plt

history = model.fit(train_dataset, validation_data=val_dataset, epochs=100)

plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()

# Analyser curves
train_loss = history.history['loss']
val_loss = history.history['val_loss']

# Overfitting check
if val_loss[-1] > train_loss[-1] * 1.5:
    print("Model is overfitting!")
```

## Pièges avancés

### 1. @tf.function caching

```python
# MAUVAIS - Caching cache aussi les side effects
@tf.function
def train_step(X, y):
    with tf.GradientTape() as tape:
        loss = model(X, training=True)
    
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    
    print(f"Loss: {loss}")  # Print seulement à la première exécution !
    return loss

# BON
@tf.function
def train_step(X, y):
    with tf.GradientTape() as tape:
        loss = model(X, training=True)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss

# Print en dehors
for X, y in dataset:
    loss = train_step(X, y)
    print(f"Loss: {loss.numpy()}")
```

### 2. FP16 underflow

```python
# MAUVAIS - Petites valeurs deviennent 0 en float16
x = tf.random.normal((10,)) * 1e-5
x = tf.cast(x, tf.float16)
# Beaucoup de zéros

# BON - Garder intermediate en float32
policy = tf.keras.mixed_precision.Policy('mixed_float16')
tf.keras.mixed_precision.set_global_policy(policy)

# Model compute en float16, output en float32
model = keras.Sequential([
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(10, dtype='float32')  # Output float32
])
```

### 3. Variable shared across calls

```python
# MAUVAIS - Variable réinitialisée à chaque call
class BadModel(keras.Model):
    def call(self, x):
        counter = tf.Variable(0)  # Créé à chaque call !
        counter.assign_add(1)
        return x

# BON - Variable créée une seule fois
class GoodModel(keras.Model):
    def __init__(self):
        super().__init__()
        self.counter = tf.Variable(0)  # Créé une seule fois
    
    def call(self, x):
        self.counter.assign_add(1)
        return x
```