# TensorFlow RAG Dataset - 03: Modèles et Couches (Keras)

## Concept Fondamental: tf.keras.Model

`tf.keras.Model` est la classe de base pour tous les modèles TensorFlow. Elle gère automatiquement :
- Les paramètres entraînables
- L'état du modèle (training vs evaluation)
- Le mouvement vers GPU/TPU
- La sauvegarde/chargement
- La compilation et l'entraînement

### Structure d'un Modèle simple

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

class SimpleNet(keras.Model):
    def __init__(self, hidden_size=64):
        super(SimpleNet, self).__init__()
        
        # Définir les couches
        self.dense1 = layers.Dense(hidden_size, activation='relu', 
                                   input_shape=(10,))
        self.dense2 = layers.Dense(2)
    
    def call(self, x, training=None):
        # Définir le flow computationnel
        x = self.dense1(x)
        x = self.dense2(x)
        return x

# Utilisation
model = SimpleNet(hidden_size=64)
x = tf.random.normal((32, 10))  # Batch de 32 samples
output = model(x)               # Appel call() automatiquement
print(output.shape)             # (32, 2)
```

### Points clés

1. **`super().__init__()`** - Initialise la classe parent
2. **`self.couches`** - Les couches sont des attributs de la classe
3. **`call()`** - Définit comment les données circulent
4. **`training` argument** - Important pour Dropout, BatchNorm
5. **Appel** - `model(x)` appelle automatiquement `call(x)`

## Couches courantes (keras.layers.*)

### Couches linéaires

```python
# Affine/Dense
fc = layers.Dense(units=20, input_shape=(10,))
# Input: (batch, 10) → Output: (batch, 20)

# Avec initialisation custom
fc = layers.Dense(
    units=20,
    kernel_initializer='xavier_uniform',
    bias_initializer='zeros',
    activation='relu'
)

# Lazy initialization (déduit input_shape)
lazy_fc = layers.Dense(units=20)
x = tf.random.normal((32, 10))
y = lazy_fc(x)  # Input_shape déduit = 10
```

### Activations

```python
# ReLU
activation = layers.ReLU()
# Ou dans Dense: activation='relu'

# Softmax (pour classification)
softmax = layers.Softmax(axis=1)  # Sur dimension 1

# Sigmoid (pour binary classification)
activation = tf.keras.activations.sigmoid
# Ou: activation='sigmoid'

# Tanh
activation = 'tanh'

# GELU (très populaire en transformers)
activation = 'gelu'

# SiLU/Swish (utilisé en modern architectures)
activation = 'swish'

# Activations personnalisées
def custom_activation(x):
    return x * tf.sigmoid(x)  # Swish

fc = layers.Dense(64, activation=custom_activation)
```

### Dropout pour régularisation

```python
# Dropout classique
dropout = layers.Dropout(rate=0.5)  # 50% des neurones désactivés
# Important: Désactivé automatiquement en eval mode

# Utilisation dans forward
class Net(keras.Model):
    def __init__(self):
        super().__init__()
        self.dense1 = layers.Dense(64, activation='relu')
        self.dropout = layers.Dropout(rate=0.3)
        self.dense2 = layers.Dense(10)
    
    def call(self, x, training=None):
        x = self.dense1(x)
        x = self.dropout(x, training=training)  # training param important
        x = self.dense2(x)
        return x

# Utilisation
model = Net()
# En training
y_train = model(x, training=True)  # Dropout actif

# En eval
y_eval = model(x, training=False)  # Dropout inactif
```

### Batch Normalization

```python
# Pour couches fully-connected
bn = layers.BatchNormalization()

# Pour images (CNN)
bn2d = layers.BatchNormalization()  # Automatiquement adapté au shape

# Utilisation
class Net(keras.Model):
    def __init__(self):
        super().__init__()
        self.dense1 = layers.Dense(64)
        self.bn1 = layers.BatchNormalization()
        self.dense2 = layers.Dense(10)
    
    def call(self, x, training=None):
        x = self.dense1(x)
        x = self.bn1(x, training=training)  # training param critique !
        x = tf.nn.relu(x)
        x = self.dense2(x)
        return x

# Important: BatchNorm se comporte différemment en train/eval
# training=True utilise batch statistics
# training=False utilise running mean/std
```

## Modèles Plus Complexes: Bloc Résiduel (ResNet style)

```python
class ConvBlock(keras.layers.Layer):
    """Conv → BatchNorm → ReLU"""
    def __init__(self, filters, kernel_size=3, stride=1):
        super().__init__()
        self.conv = layers.Conv2D(filters, kernel_size, strides=stride,
                                  padding='same')
        self.bn = layers.BatchNormalization()
    
    def call(self, x, training=None):
        x = self.conv(x)
        x = self.bn(x, training=training)
        x = tf.nn.relu(x)
        return x

class ResidualBlock(keras.layers.Layer):
    """Bloc résiduel"""
    def __init__(self, filters, stride=1):
        super().__init__()
        self.conv1 = ConvBlock(filters, stride=stride)
        self.conv2 = layers.Sequential([
            layers.Conv2D(filters, 3, padding='same'),
            layers.BatchNormalization()
        ])
        
        # Skip connection
        if stride != 1:
            self.skip = layers.Conv2D(filters, 1, strides=stride)
        else:
            self.skip = None
    
    def call(self, x, training=None):
        identity = x
        
        out = self.conv1(x, training=training)
        out = self.conv2(out, training=training)
        
        # Skip connection avec adaptation si stride
        if self.skip is not None:
            identity = self.skip(x)
        
        out = out + identity
        out = tf.nn.relu(out)
        return out

# Test
block = ResidualBlock(filters=64)
x = tf.random.normal((4, 32, 32, 64))
y = block(x, training=True)
print(y.shape)  # (4, 32, 32, 64)
```

## Sequential pour modèles simples

```python
# Au lieu d'une classe complète
model = keras.Sequential([
    layers.Dense(64, activation='relu', input_shape=(10,)),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.BatchNormalization(),
    layers.Dense(10)
])

x = tf.random.normal((32, 10))
y = model(x, training=True)

# Compiler
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Entraîner
model.fit(X_train, y_train, epochs=10, batch_size=32)
```

Limitation: Difficile pour architectures complexes ou avec branchements.

## Training vs Evaluation Mode

```python
model = keras.Sequential([
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    layers.BatchNormalization(),
    layers.Dense(10)
])

x = tf.random.normal((32, 10))

# Training mode
y1 = model(x, training=True)
# Dropout: 50% des neurones désactivés
# BatchNorm: Utilise batch statistics

# Evaluation mode
y2 = model(x, training=False)
# Dropout: Tous les neurones actifs
# BatchNorm: Utilise running mean/std

# Résultats différents !
print(tf.reduce_mean((y1 - y2) ** 2))  # Non-zéro
```

### Pourquoi c'est important

```python
# MAUVAIS - Gradients calculés en eval mode
model.trainable = True  # Mais training=False
with tf.GradientTape() as tape:
    y = model(x, training=False)  # ✗ Dropout désactivé, BatchNorm wrong
    loss = criterion(y, target)

gradients = tape.gradient(loss, model.trainable_variables)

# BON - Gradients en training mode
with tf.GradientTape() as tape:
    y = model(x, training=True)  # ✓ Dropout actif, BatchNorm correct
    loss = criterion(y, target)

gradients = tape.gradient(loss, model.trainable_variables)

# Et evaluation sans gradients
y_val = model(val_data, training=False)
```

## Gestion des paramètres

```python
model = keras.Sequential([
    layers.Dense(64, activation='relu', input_shape=(10,)),
    layers.Dense(10)
])

# Accéder aux paramètres
for param in model.trainable_variables:
    print(param.shape)

# Ou nommés
for i, layer in enumerate(model.layers):
    print(f"Layer {i}: {layer.name}")
    for var in layer.trainable_variables:
        print(f"  {var.name}: {var.shape}")

# Filtrer par critère
weights_only = [v for v in model.trainable_variables if 'kernel' in v.name]
biases_only = [v for v in model.trainable_variables if 'bias' in v.name]

# Geler certaines couches
model.layers[0].trainable = False  # Première couche gelée
# Les paramètres de layer[0] ne seront pas dans trainable_variables

# Compter les paramètres
model.summary()  # Affiche statistiques détaillées
```

## Sauvegarde et Chargement

```python
model = keras.Sequential([
    layers.Dense(64, activation='relu', input_shape=(10,)),
    layers.Dense(2)
])

# Sauvegarder le modèle complet (recommandé)
model.save('model.keras')  # Nouveau format (h5 ancien)

# Charger
model = keras.models.load_model('model.keras')

# Ou sauvegarder poids seulement
model.save_weights('model_weights.h5')

# Charger poids
model = keras.Sequential([...])  # Créer architecture
model.load_weights('model_weights.h5')

# Format SavedModel (production)
model.save('model_savedmodel')

# Charger SavedModel
loaded_model = keras.models.load_model('model_savedmodel')

# En production
model.compile(optimizer='adam', loss='mse')
predictions = model(test_data, training=False)
```

## Functional API pour architectures complexes

```python
# Pour modèles avec branchements
inputs = keras.Input(shape=(10,))

x = layers.Dense(64, activation='relu')(inputs)
x = layers.Dropout(0.3)(x)

# Branche 1
branch1 = layers.Dense(32, activation='relu')(x)
branch1 = layers.Dense(10)(branch1)

# Branche 2
branch2 = layers.Dense(16, activation='relu')(x)
branch2 = layers.Dense(10)(branch2)

# Fusion
merged = layers.Concatenate()([branch1, branch2])
outputs = layers.Dense(1)(merged)

model = keras.Model(inputs=inputs, outputs=outputs)

# Utilisation
y = model(x)
```

## Pièges courants

### 1. Oublier training argument

```python
# MAUVAIS - training=None (défaut)
y = model(x)  # Dropout et BatchNorm comportement ambigu

# BON
y_train = model(x, training=True)    # Entraînement
y_eval = model(x, training=False)    # Évaluation
```

### 2. Paramètres non enregistrés

```python
# MAUVAIS - self.weight ne sera pas dans trainable_variables
class BadNet(keras.Model):
    def __init__(self):
        super().__init__()
        self.weight = tf.Variable(tf.random.normal((10, 10)))
    
    def call(self, x):
        return x @ self.weight

# BON - Utiliser une couche
class GoodNet(keras.Model):
    def __init__(self):
        super().__init__()
        self.dense = layers.Dense(10)
    
    def call(self, x):
        return self.dense(x)
```

### 3. Appel de call() vs modèle()

```python
# Les deux fonctionnent, mais:
model = keras.Sequential([layers.Dense(10)])

# Préférer model(x) plutôt que model.call(x)
y = model(x)  # ✓ Préféré
y = model.call(x)  # Fonctionne mais moins lisible
```

### 4. Build implicite

```python
# Les couches Keras construisent le graphe sur premier call
model = keras.Sequential([
    layers.Dense(64),  # input_shape pas encore défini
    layers.Dense(10)
])

# Pas encore construit
print(model.weights)  # []

# Après premier call
x = tf.random.normal((32, 10))
y = model(x)

# Maintenant construit
print(len(model.weights))  # 4 (2 couches * 2 params)

# Ou build explicite
model.build(input_shape=(None, 10))
print(len(model.weights))  # 4
```