# TensorFlow RAG Dataset - 04: tf.data et Preprocessing

## Datasets et Data Pipelines

TensorFlow utilise `tf.data.Dataset` pour les pipelines de chargement de données. C'est plus performant et flexible que les boucles basiques.

### Créer un Dataset personnalisé

```python
import tensorflow as tf
import numpy as np

# Option 1: À partir de tensors/numpy
X = np.random.randn(1000, 10)
y = np.random.randint(0, 2, 1000)

dataset = tf.data.Dataset.from_tensor_slices((X, y))

# Option 2: À partir de générateur
def data_generator():
    for i in range(1000):
        x = np.random.randn(10)
        y = np.random.randint(0, 2)
        yield x, y

dataset = tf.data.Dataset.from_generator(
    data_generator,
    output_signature=(
        tf.TensorSpec(shape=(10,), dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int32)
    )
)

# Option 3: Dataset personnalisé custom
class CustomDataset(tf.data.Dataset):
    def __new__(cls, X, y):
        return tf.data.Dataset.from_tensor_slices((X, y))

dataset = CustomDataset(X, y)

print(len(dataset))  # 1000 itérations
```

### Pipeline: Batching, Shuffling, Preprocessing

```python
# Créer dataset de base
dataset = tf.data.Dataset.from_tensor_slices((X, y))

# Étape 1: Shuffle (important pour training)
dataset = dataset.shuffle(buffer_size=1000)  # Mélanger dans buffer

# Étape 2: Batch
dataset = dataset.batch(batch_size=32)  # Grouper en batches

# Étape 3: Prefetch (charger en parallèle)
dataset = dataset.prefetch(tf.data.AUTOTUNE)

# Utilisation
for X_batch, y_batch in dataset:
    print(f"X batch shape: {X_batch.shape}, y batch shape: {y_batch.shape}")
    # X batch shape: (32, 10), y batch shape: (32,)
    break
```

### Paramètres clés du Pipeline

```python
# Ensemble, voici le pattern complet
dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))

# Configuration optimale
dataset = (dataset
    .shuffle(buffer_size=1000)      # Mélanger aléatoire
    .batch(batch_size=32)            # Batching
    .prefetch(tf.data.AUTOTUNE)      # Chargement parallèle auto
)

# Validation (jamais shuffle)
val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
val_dataset = (val_dataset
    .batch(batch_size=64)            # Batch plus grand OK
    .prefetch(tf.data.AUTOTUNE)
)

# Options avancées
dataset = (dataset
    .shuffle(buffer_size=10000)
    .batch(32)
    .prefetch(tf.data.AUTOTUNE)
    .repeat(num_epochs)  # Répéter le dataset
    .cache()             # Cache en RAM (si possible)
    .take(1000)          # Prendre que 1000 exemples
)
```

## Datasets intégrés TensorFlow

```python
from tensorflow import keras

# MNIST
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
# X_train: (60000, 28, 28), y_train: (60000,)

# CIFAR-10
(X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()
# X_train: (50000, 32, 32, 3)

# Créer datasets
train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
train_dataset = (train_dataset
    .shuffle(60000)
    .batch(32)
    .prefetch(tf.data.AUTOTUNE)
)
```

## Preprocessing et Transformations

### Transformations de base

```python
# Utiliser map() pour appliquer des transformations
def preprocess(x, y):
    # Normaliser images [0, 255] → [0, 1]
    x = tf.cast(x, tf.float32) / 255.0
    return x, y

dataset = dataset.map(preprocess)

# Transformations plus complexes
def augment_and_normalize(x, y):
    # Data augmentation
    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_crop(x, size=[28, 28, 1])
    x = tf.image.random_brightness(x, max_delta=0.2)
    
    # Normalisation
    x = (x - 128.0) / 255.0
    
    return x, y

train_dataset = train_dataset.map(
    augment_and_normalize,
    num_parallel_calls=tf.data.AUTOTUNE  # Paralléliser
)
```

### Data Augmentation pour images

```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Option 1: ImageDataGenerator (legacy mais simple)
train_datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.2,
    fill_mode='nearest'
)

# Option 2: tf.image operations (moderne)
def augment_image(image):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.rot90(image, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
    image = tf.image.random_brightness(image, 0.2)
    image = tf.image.random_contrast(image, 0.8, 1.2)
    return image

# Option 3: keras.Sequential layers (recommandé)
data_augmentation = keras.Sequential([
    keras.layers.RandomFlip("horizontal"),
    keras.layers.RandomRotation(0.1),
    keras.layers.RandomZoom(0.2),
])

# Utilisation
augmented_images = data_augmentation(images, training=True)
```

### Normalisation Custom

```python
# Calculer mean/std du dataset
def compute_statistics(dataset):
    """Calculer mean et std du dataset complet"""
    count = 0
    mean = 0.0
    m2 = 0.0  # Pour variance numérique
    
    for x, _ in dataset:
        x = tf.cast(x, tf.float32)
        batch_mean = tf.reduce_mean(x, axis=0)
        count += 1
        delta = batch_mean - mean
        mean += delta / count
        m2 += tf.reduce_sum((x - batch_mean) ** 2, axis=0)
    
    variance = m2 / count
    std = tf.sqrt(variance)
    
    return mean, std

train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))

# Passer batch_size=None pour avoir tout le dataset
mean, std = compute_statistics(train_dataset)

def normalize(x, y):
    x = (x - mean) / (std + 1e-8)
    return x, y

train_dataset = train_dataset.map(normalize)
```

## Train/Val/Test Split

```python
# À partir d'arrays
X = np.random.randn(1000, 10)
y = np.random.randint(0, 2, 1000)

# Créer dataset
dataset = tf.data.Dataset.from_tensor_slices((X, y))

# Split 70/15/15
dataset_size = len(X)
train_size = int(0.7 * dataset_size)
val_size = int(0.15 * dataset_size)

train_dataset = dataset.take(train_size)
remaining = dataset.skip(train_size)

val_dataset = remaining.take(val_size)
test_dataset = remaining.skip(val_size)

# Pipelines
train_dataset = train_dataset.shuffle(1000).batch(32).prefetch(tf.data.AUTOTUNE)
val_dataset = val_dataset.batch(64).prefetch(tf.data.AUTOTUNE)
test_dataset = test_dataset.batch(64).prefetch(tf.data.AUTOTUNE)
```

## Training Loop Complète avec tf.data

```python
import tensorflow as tf
from tensorflow import keras

model = keras.Sequential([
    keras.layers.Dense(64, activation='relu', input_shape=(10,)),
    keras.layers.Dense(2)
])

# Compiler
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# Préparer datasets
train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
train_dataset = (train_dataset
    .shuffle(1000)
    .batch(32)
    .prefetch(tf.data.AUTOTUNE)
)

val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
val_dataset = (val_dataset
    .batch(64)
    .prefetch(tf.data.AUTOTUNE)
)

# Entraîner (automatique)
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=10,
    verbose=1
)

# Ou training loop custom
@tf.function
def train_step(X_batch, y_batch):
    with tf.GradientTape() as tape:
        y_pred = model(X_batch, training=True)
        loss = keras.losses.sparse_categorical_crossentropy(
            y_batch, y_pred, from_logits=True
        )
        loss = tf.reduce_mean(loss)
    
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    
    return loss

optimizer = keras.optimizers.Adam(learning_rate=0.001)

for epoch in range(10):
    for X_batch, y_batch in train_dataset:
        loss = train_step(X_batch, y_batch)
    print(f"Epoch {epoch}, Loss: {loss:.4f}")
```

## @tf.function pour Performance

```python
# Sans @tf.function - Exécution eager (lent)
def train_step(X, y):
    with tf.GradientTape() as tape:
        y_pred = model(X, training=True)
        loss = criterion(y_pred, y)
    
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss

# Avec @tf.function - Compilé en graph (rapide)
@tf.function
def train_step(X, y):
    with tf.GradientTape() as tape:
        y_pred = model(X, training=True)
        loss = criterion(y_pred, y)
    
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss

# Première exécution compile la fonction (lent)
# Exécutions suivantes utilisent le graph (rapide)
for X, y in train_dataset:
    loss = train_step(X, y)  # 2-3x plus rapide
```

## Operationelles courantes

### Cache

```python
# Cacher le dataset en RAM (si possible)
dataset = (dataset
    .shuffle(1000)
    .cache()           # Cache après shuffle
    .batch(32)
    .prefetch(tf.data.AUTOTUNE)
)

# Ou cacher dans fichier
dataset = dataset.cache('cache.tf')
```

### Repeat et Cycle

```python
# Répéter le dataset N fois
dataset = dataset.repeat(num_epochs)

# Ou infiniment (utile pour custom training loops)
dataset = dataset.repeat()  # Répète indéfiniment

# Pour une epoch :
for step, (X, y) in enumerate(dataset):
    if step >= steps_per_epoch:
        break
```

### Take et Skip

```python
# Prendre les 100 premiers exemples
small_dataset = dataset.take(100)

# Sauter les 100 premiers
remaining = dataset.skip(100)

# Utile pour debugging
small_train = train_dataset.take(10)  # Prendre 10 batches
```

## Performance Tips

```python
# 1. Pipeline optimal
dataset = (dataset
    .shuffle(buffer_size=10000)          # Buffer assez grand
    .batch(batch_size=128)               # Batch size grand
    .prefetch(tf.data.AUTOTUNE)          # Chargement parallèle
    .cache()                             # Cache en RAM
)

# 2. Paralléliser prétraitement
dataset = dataset.map(
    preprocess_function,
    num_parallel_calls=tf.data.AUTOTUNE  # Auto-paralléliser
)

# 3. Réduire transformations
# Pré-traiter data avant d'en faire dataset
X_preprocessed = preprocess_entire_dataset(X)
dataset = tf.data.Dataset.from_tensor_slices((X_preprocessed, y))

# 4. Interleave pour IO
dataset = tf.data.Dataset.from_tensor_slices(file_paths)
dataset = dataset.interleave(
    tf.data.TextLineDataset,
    cycle_length=4,
    num_parallel_calls=tf.data.AUTOTUNE
)
```

## Pièges courants

### 1. Shuffle en validation

```python
# MAUVAIS
val_dataset = val_dataset.shuffle(1000)

# BON - Pas de shuffle en validation
val_dataset = val_dataset.batch(64).prefetch(tf.data.AUTOTUNE)
```

### 2. Pas de prefetch

```python
# MAUVAIS - Attend que batch précédent finisse le training
dataset = dataset.batch(32)

# BON - Prefetch charge le prochain batch pendant entraînement
dataset = dataset.batch(32).prefetch(tf.data.AUTOTUNE)
```

### 3. Énorme buffer_size

```python
# MAUVAIS - Énorme buffer = énorme RAM
dataset = dataset.shuffle(buffer_size=1000000)

# BON - Buffer assez grand mais raisonnable
dataset = dataset.shuffle(buffer_size=10000)
```

### 4. Oublier de batch

```python
# MAUVAIS - Pas de batching, chaque exemple individuellement
for x, y in dataset:
    # x shape: () ou (10,) - un seul exemple !

# BON
dataset = dataset.batch(32)

for x, y in dataset:
    # x shape: (32, 10) - batch de 32
```

### 5. Type de données incorrect

```python
# MAUVAIS - numpy array pas converti
dataset = tf.data.Dataset.from_tensor_slices((X, y))  # X est numpy
# Conversion implicite, peut être lent

# BON - Convertir d'abord
X = tf.constant(X, dtype=tf.float32)
y = tf.constant(y, dtype=tf.int32)
dataset = tf.data.Dataset.from_tensor_slices((X, y))
```