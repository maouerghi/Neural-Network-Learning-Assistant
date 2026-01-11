# TensorFlow RAG Dataset - 02: Gradients et Différenciation Automatique

## Concept Fondamental: GradientTape et Automatic Differentiation

TensorFlow trace automatiquement les opérations sur les tensors pour calculer les gradients sans code manuel. Le mécanisme principal est `tf.GradientTape`.

### Comment fonctionne GradientTape ?

`tf.GradientTape` enregistre les opérations dans un **contexte** :

1. Tu crées un contexte `with tf.GradientTape():`
2. Toutes les opérations sur les Variables sont tracées
3. `tape.gradient()` calcule les dérivées (chaîne de dérivation)

### Utilisation basique

```python
import tensorflow as tf

# Variables (à différencier)
x = tf.Variable(2.0)
y = tf.Variable(3.0)

# Enregistrer les opérations
with tf.GradientTape() as tape:
    # Forward pass
    z = x * y           # Opération 1
    w = z + x           # Opération 2
    loss = w ** 2       # Loss function

# Backward pass
# Calculer gradients de loss par rapport à x et y
dx = tape.gradient(loss, x)
dy = tape.gradient(loss, y)

print(f"∂loss/∂x = {dx}")  # Résultat numérique
print(f"∂loss/∂y = {dy}")  # Résultat numérique

# Vérification manuelle:
# loss = w² = (z + x)² = (x*y + x)² = (x*(y+1))²
# ∂loss/∂x = 2*(x*(y+1)) * (y+1) = 2*x*(y+1)² = 2*2*16 = 64
# ∂loss/∂y = 2*(x*(y+1)) * x = 2*x²*(y+1) = 2*4*4 = 32
```

### Gradient de plusieurs variables

```python
x = tf.Variable(2.0)
y = tf.Variable(3.0)

with tf.GradientTape() as tape:
    z = x ** 2 + y ** 3
    loss = z

# Méthode 1: Gradients individuels
dx = tape.gradient(loss, x)
dy = tape.gradient(loss, y)

# Méthode 2: Gradients listés (plus efficace)
x = tf.Variable(2.0)
y = tf.Variable(3.0)

with tf.GradientTape() as tape:
    z = x ** 2 + y ** 3
    loss = z

grads = tape.gradient(loss, [x, y])
# grads[0] = ∂loss/∂x
# grads[1] = ∂loss/∂y
```

### Gradients de Constantes

```python
# Par défaut, les Constantes ne sont pas tracées
x = tf.constant(2.0)

with tf.GradientTape() as tape:
    y = x ** 2

gradient = tape.gradient(y, x)  # None ! Constant pas tracée

# Pour tracer une Constant, utiliser watch()
x = tf.constant(2.0)

with tf.GradientTape() as tape:
    tape.watch(x)  # Déclarer qu'on veut les gradients
    y = x ** 2

gradient = tape.gradient(y, x)  # 4.0 ✓
```

## Training Loop simple

```python
import tensorflow as tf

# 1. Données
X = tf.random.normal((100, 10))  # 100 samples, 10 features
y = tf.random.normal((100, 1))   # 100 labels

# 2. Modèle (juste une régression linéaire pour demo)
class LinearModel(tf.Module):
    def __init__(self):
        super().__init__()
        self.w = tf.Variable(tf.random.normal((10, 1)))
        self.b = tf.Variable(tf.zeros((1,)))
    
    def __call__(self, x):
        return x @ self.w + self.b

model = LinearModel()

# 3. Optimizer
optimizer = tf.keras.optimizers.SGD(learning_rate=0.01)

# 4. Training loop
for epoch in range(10):
    with tf.GradientTape() as tape:
        # Forward pass
        y_pred = model(X)
        loss = tf.reduce_mean((y_pred - y) ** 2)  # MSE
    
    # Backward pass - IMPORTANT
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    
    if (epoch + 1) % 2 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.numpy():.4f}")
```

### Utiliser avec Keras Model (plus simple)

```python
# Avec Keras (beaucoup plus simple)
model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(10,)),
    tf.keras.layers.Dense(1)
])

model.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
    loss='mse'
)

# Training automatique
history = model.fit(X, y, epochs=10, batch_size=32)
```

## Contrôle de la différenciation

### tf.stop_gradient() pour casser le graphe

```python
x = tf.Variable(2.0)

with tf.GradientTape() as tape:
    y = x ** 2
    # Empêcher gradients de passer plus loin
    z = tf.stop_gradient(y) + 1
    loss = z ** 2

gradient = tape.gradient(loss, x)  # None ! Gradient arrêté

# Cas d'usage: Progressive GAN, adversarial examples, RL
```

### persistent_tape pour gradients multiples

```python
x = tf.Variable([1.0, 2.0])
y = tf.Variable([3.0, 4.0])

# Normalement, tape se ferme après un gradient
with tf.GradientTape() as tape:
    z = x ** 2 + y ** 2
    
grad_x = tape.gradient(z, x)
# tape.gradient(z, y)  # Erreur ! Tape détruite

# Avec persistent_tape
with tf.GradientTape(persistent=True) as tape:
    z = x ** 2 + y ** 2
    
grad_x = tape.gradient(z, x)
grad_y = tape.gradient(z, y)  # ✓ Fonctionne
del tape  # Important pour libérer mémoire
```

### tf.GradientTape() implicite dans training

```python
# Dans une boucle d'entraînement, tu refais un nouveau tape à chaque itération
# Le tape se détruit automatiquement à la fin du bloc with

for epoch in range(10):
    for X_batch, y_batch in train_loader:
        # Nouveau tape pour chaque batch
        with tf.GradientTape() as tape:
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
        
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
```

## Gradients de second ordre (Hessian)

```python
x = tf.Variable(3.0)

with tf.GradientTape() as tape2:
    with tf.GradientTape() as tape1:
        y = x ** 3
    
    # Gradient de premier ordre
    dy_dx = tape1.gradient(y, x)

# Gradient de second ordre
d2y_dx2 = tape2.gradient(dy_dx, x)

print(f"y = {y}")           # 27
print(f"dy/dx = {dy_dx}")   # 27 (3*x²)
print(f"d²y/dx² = {d2y_dx2}")  # 18 (6*x)
```

## Pièges courants avec Gradients

### 1. Variables vs Constants

```python
# MAUVAIS - Constant n'est pas tracée
x = tf.constant([2.0, 3.0])

with tf.GradientTape() as tape:
    y = x ** 2
    loss = tf.reduce_sum(y)

gradient = tape.gradient(loss, x)  # None !

# BON - Utiliser Variable
x = tf.Variable([2.0, 3.0])

with tf.GradientTape() as tape:
    y = x ** 2
    loss = tf.reduce_sum(y)

gradient = tape.gradient(loss, x)  # [4. 6.] ✓
```

### 2. Oublier tape.gradient()

```python
# MAUVAIS - Gradients jamais calculés
x = tf.Variable(2.0)

with tf.GradientTape() as tape:
    loss = x ** 2

# Gradients jamais appliqués !
optimizer.apply_gradients(zip([], []))

# BON
x = tf.Variable(2.0)

with tf.GradientTape() as tape:
    loss = x ** 2

grads = tape.gradient(loss, [x])
optimizer.apply_gradients(zip(grads, [x]))
```

### 3. Tape en dehors du contexte

```python
# MAUVAIS
tape = tf.GradientTape()
x = tf.Variable(2.0)
y = x ** 2
tape.gradient(y, x)  # Erreur ! Tape pas activée

# BON
with tf.GradientTape() as tape:
    y = x ** 2
    gradient = tape.gradient(y, x)  # Dedans le bloc
```

### 4. Modification de Variables pendant gradient

```python
# MAUVAIS - Variables modifiées pendant tape tracent les modifications
x = tf.Variable(2.0)

with tf.GradientTape() as tape:
    y = x ** 2
    x.assign(3.0)  # Modification !
    z = x ** 2
    loss = y + z

gradient = tape.gradient(loss, x)  # Résultat imprévisible

# BON - Pas de modification pendant tape
x = tf.Variable(2.0)

with tf.GradientTape() as tape:
    y = x ** 2
    z = y + 1

gradient = tape.gradient(z, x)  # 4.0
```

## Cas avancé: Gradients personnalisés

```python
@tf.custom_gradient
def my_square(x):
    """Custom gradient pour x²"""
    def grad(dy):
        return dy * 2 * x
    
    return x ** 2, grad

x = tf.Variable(3.0)

with tf.GradientTape() as tape:
    y = my_square(x)

gradient = tape.gradient(y, x)  # Utilise custom grad
print(gradient)  # 6.0 (2*3)
```

## Pattern fondamental

```python
# 1. Setup
x = tf.Variable(initial_value)
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

# 2. Training loop
for epoch in range(num_epochs):
    for X_batch, y_batch in train_loader:
        
        # 3. Forward + Backward
        with tf.GradientTape() as tape:
            y_pred = model(X_batch, training=True)
            loss = criterion(y_batch, y_pred)
        
        # 4. Compute gradients
        gradients = tape.gradient(loss, model.trainable_variables)
        
        # 5. Apply gradients
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        
        # 6. Optional: Gradient clipping
        # gradients = [tf.clip_by_norm(g, 1.0) for g in gradients]
```

C'est ce pattern que tu répèteras dans 99% de tes trainings TensorFlow.

## Comparaison: PyTorch vs TensorFlow

| PyTorch | TensorFlow |
|---------|-----------|
| `requires_grad=True` | `tf.Variable` |
| `backward()` | `tape.gradient()` |
| `optimizer.zero_grad()` | Automatique |
| `optimizer.step()` | `optimizer.apply_gradients()` |
| Graphe dynamique | Eager par défaut (graphe optionnel) |

TensorFlow 2.x est plus simple pour beaucoup de cas avec Keras, mais moins flexible pour recherche.