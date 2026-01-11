# TensorFlow RAG Dataset - 05: Optimiseurs et Learning Rate Scheduling

## Optimiseurs fondamentaux

TensorFlow/Keras propose plusieurs optimiseurs optimisés pour le deep learning :

### SGD (Stochastic Gradient Descent)

```python
import tensorflow as tf
from tensorflow import keras

optimizer = keras.optimizers.SGD(
    learning_rate=0.01,
    momentum=0.9,           # Norme: 0.9
    decay=0.0001,           # Learning rate decay
    nesterov=True           # Nesterov momentum
)

# Utilisation dans training loop
model.compile(
    optimizer=optimizer,
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(X_train, y_train, epochs=10, batch_size=32)

# Ou dans custom loop
@tf.function
def train_step(X_batch, y_batch):
    with tf.GradientTape() as tape:
        y_pred = model(X_batch, training=True)
        loss = criterion(y_pred, y_batch)
    
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss
```

### Adam (Adaptive Moment Estimation)

```python
# L'optimiseur le plus populaire en deep learning
optimizer = keras.optimizers.Adam(
    learning_rate=0.001,     # Défaut 0.001
    beta_1=0.9,              # Momentum
    beta_2=0.999,            # RMSprop
    epsilon=1e-8,            # Stabilité numérique
    decay=0.0                # Learning rate decay
)

# Plus facile à tuner que SGD
model.compile(
    optimizer=optimizer,
    loss='mse',
    metrics=['mae']
)
```

### AdamW (Adam avec Weight Decay découplé)

```python
# Préféré à Adam pour deep learning moderne
optimizer = keras.optimizers.experimental.AdamW(
    learning_rate=0.001,
    weight_decay=0.01           # Découplé du gradient descent
)

# Meilleure régularisation que Adam
model.compile(optimizer=optimizer, loss='mse')
```

### Comparaison des optimiseurs

```python
# Pour vision (CNN) - SGD est traditionnel
optimizer = keras.optimizers.SGD(learning_rate=0.1, momentum=0.9)

# Pour NLP/Transformers (Adam est meilleur)
optimizer = keras.optimizers.Adam(learning_rate=1e-4)

# Pour modern deep learning (AdamW recommandé)
optimizer = keras.optimizers.experimental.AdamW(learning_rate=0.001)

# Empiriquement:
# SGD + momentum: Lent à converger, meilleure généralisation finale
# Adam: Converge vite, généralisation parfois moins bonne
# AdamW: Meilleur des deux mondes (moderne)
```

## Learning Rate Scheduling

Le learning rate fixe n'est pas optimal. On veut le réduire quand on stagne.

### ExponentialDecay

```python
initial_learning_rate = 0.1
decay_steps = 100000
decay_rate = 0.96

lr_schedule = keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=initial_learning_rate,
    decay_steps=decay_steps,
    decay_rate=decay_rate,
    staircase=True  # Decay par étapes ou continu
)

optimizer = keras.optimizers.SGD(learning_rate=lr_schedule)

model.compile(optimizer=optimizer, loss='mse')
model.fit(X_train, y_train, epochs=100)
```

### StepDecay

```python
# Réduire LR à intervalles fixes
def step_decay(epoch):
    initial_lr = 0.1
    if epoch < 10:
        return initial_lr
    elif epoch < 20:
        return initial_lr * 0.1
    else:
        return initial_lr * 0.01

lr_callback = keras.callbacks.LearningRateScheduler(step_decay)

model.compile(optimizer='sgd', loss='mse')
model.fit(
    X_train, y_train,
    epochs=30,
    callbacks=[lr_callback]
)
```

### CosineDecay (Cosine Annealing)

```python
# LR suit une courbe cosinus
initial_learning_rate = 0.1
decay_steps = 1000

lr_schedule = keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=initial_learning_rate,
    decay_steps=decay_steps,
    alpha=0.0  # LR minimum
)

optimizer = keras.optimizers.SGD(learning_rate=lr_schedule)

model.compile(optimizer=optimizer, loss='mse')
model.fit(X_train, y_train, epochs=10)
```

### ReduceLROnPlateau (meilleur pour production)

```python
# Réduire LR basé sur métrique de validation
reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',          # Métrique à monitorer
    factor=0.1,                   # LR *= 0.1
    patience=5,                   # Attendre 5 epochs sans amélioration
    min_lr=1e-6,                 # LR minimum
    verbose=1
)

model.compile(optimizer='adam', loss='mse')
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    callbacks=[reduce_lr]
)
```

## Warmup (augmentation initiale du LR)

```python
# Initialement LR est trop grand
# Warmup: augmenter progressivement pendant quelques epochs

class LinearWarmupDecay(keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, initial_learning_rate, warmup_steps, total_steps):
        super().__init__()
        self.initial_learning_rate = initial_learning_rate
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
    
    def __call__(self, step):
        if step < self.warmup_steps:
            # Augmenter linéairement
            return self.initial_learning_rate * step / self.warmup_steps
        else:
            # Après warmup: cosine decay
            progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            return self.initial_learning_rate * 0.5 * (1 + tf.math.cos(tf.constant(3.14159) * progress))
    
    def get_config(self):
        return {
            'initial_learning_rate': self.initial_learning_rate,
            'warmup_steps': self.warmup_steps,
            'total_steps': self.total_steps
        }

# Utilisation
lr_schedule = LinearWarmupDecay(
    initial_learning_rate=0.001,
    warmup_steps=1000,
    total_steps=10000
)

optimizer = keras.optimizers.Adam(learning_rate=lr_schedule)
model.compile(optimizer=optimizer, loss='mse')
model.fit(X_train, y_train, epochs=100)
```

## Gradient Clipping (stabilité d'entraînement)

```python
# Clipper gradients si trop grands (exploding gradients)

optimizer = keras.optimizers.Adam(learning_rate=0.001)
optimizer.clipvalue = 1.0  # Clip par valeur
# Ou
optimizer.clipnorm = 1.0   # Clip par norme (mieux)

model.compile(optimizer=optimizer, loss='mse')

# Ou dans custom training loop
@tf.function
def train_step(X_batch, y_batch):
    with tf.GradientTape() as tape:
        y_pred = model(X_batch, training=True)
        loss = criterion(y_pred, y_batch)
    
    gradients = tape.gradient(loss, model.trainable_variables)
    # Clipper gradients
    clipped_gradients = [tf.clip_by_norm(g, 1.0) for g in gradients]
    optimizer.apply_gradients(zip(clipped_gradients, model.trainable_variables))
    return loss
```

Utile pour RNN/Transformers où gradients peuvent exploser.

## Early Stopping

```python
# Arrêter entraînement si validation loss ne s'améliore pas
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,              # Attendre 5 epochs
    min_delta=0.001,         # Amélioration minimale
    restore_best_weights=True  # Restaurer meilleurs poids
)

model.compile(optimizer='adam', loss='mse')
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=1000,
    callbacks=[early_stopping],
    verbose=0
)

print(f"Stopped at epoch {len(history.history['loss'])}")
```

## Accumulation de gradients (pseudo large batch)

Quand batch_size limité par GPU memory mais on veut grands batches:

```python
accumulation_steps = 4
optimizer = keras.optimizers.Adam(learning_rate=0.001)

@tf.function
def train_step_accumulated(X_batch, y_batch, tape_accum, grad_accum):
    with tf.GradientTape() as tape:
        y_pred = model(X_batch, training=True)
        loss = criterion(y_pred, y_batch) / accumulation_steps
    
    gradients = tape.gradient(loss, model.trainable_variables)
    
    # Accumuler gradients
    for i, g in enumerate(gradients):
        if grad_accum[i] is None:
            grad_accum[i] = g
        else:
            grad_accum[i] += g
    
    return loss

# Ou plus simplement avec custom training loop
accumulated_grads = [None] * len(model.trainable_variables)

for batch_idx, (X_batch, y_batch) in enumerate(train_dataset):
    with tf.GradientTape() as tape:
        y_pred = model(X_batch, training=True)
        loss = criterion(y_pred, y_batch) / accumulation_steps
    
    gradients = tape.gradient(loss, model.trainable_variables)
    
    # Accumuler
    for i, g in enumerate(gradients):
        if accumulated_grads[i] is None:
            accumulated_grads[i] = g
        else:
            accumulated_grads[i] += g
    
    # Appliquer tous les accumulation_steps
    if (batch_idx + 1) % accumulation_steps == 0:
        optimizer.apply_gradients(zip(accumulated_grads, model.trainable_variables))
        accumulated_grads = [None] * len(model.trainable_variables)

# Effet: Équivalent à batch_size * accumulation_steps
# Mais avec memory de batch_size seul
```

## Pattern complet: Training avec tous les éléments

```python
import tensorflow as tf
from tensorflow import keras

# 1. Créer modèle
model = keras.Sequential([
    keras.layers.Dense(64, activation='relu', input_shape=(10,)),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(2)
])

# 2. Learning rate schedule
lr_schedule = keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=0.001,
    decay_steps=10000,
    decay_rate=0.96
)

# 3. Optimizer
optimizer = keras.optimizers.Adam(
    learning_rate=lr_schedule,
    clipnorm=1.0
)

# 4. Callbacks
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7
    ),
    keras.callbacks.ModelCheckpoint(
        'best_model.keras',
        monitor='val_loss',
        save_best_only=True
    )
]

# 5. Compiler
model.compile(
    optimizer=optimizer,
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# 6. Fit (entraîner)
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=100,
    callbacks=callbacks,
    verbose=1
)

# 7. Évaluer
test_loss, test_accuracy = model.evaluate(test_dataset)
print(f"Test accuracy: {test_accuracy:.4f}")
```

## Pièges courants

### 1. Learning rate trop élevé

```python
# Si loss devient NaN → LR trop haut
# Réduire de 10x si doute

# MAUVAIS
optimizer = keras.optimizers.Adam(learning_rate=0.1)

# BON
optimizer = keras.optimizers.Adam(learning_rate=0.0001)
```

### 2. Pas de learning rate schedule

```python
# MAUVAIS - LR fixe, peut converger mal
model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01), loss='mse')

# BON - Réduire LR avec le temps
lr_schedule = keras.optimizers.schedules.ExponentialDecay(0.01, 10000, 0.96)
optimizer = keras.optimizers.SGD(learning_rate=lr_schedule)
model.compile(optimizer=optimizer, loss='mse')
```

### 3. Weight decay vs L2 regularization

```python
# MAUVAIS - L2 reg dans loss (affecte aussi l'optimizer)
def loss_with_l2(y_true, y_pred):
    mse = keras.losses.mse(y_true, y_pred)
    l2 = 0.01 * sum([tf.reduce_sum(w ** 2) for w in model.weights])
    return mse + l2

# BON - Weight decay dans optimizer ou couches
optimizer = keras.optimizers.experimental.AdamW(learning_rate=0.001, weight_decay=0.01)
# Ou dans Dense layer
layer = keras.layers.Dense(64, kernel_regularizer=keras.regularizers.l2(0.01))
```

### 4. Gradient clipping mal appliqué

```python
# MAUVAIS - Clipping par valeur (peut affecter direction)
optimizer.clipvalue = 1.0

# BON - Clipping par norme (préserve direction)
optimizer.clipnorm = 1.0
```