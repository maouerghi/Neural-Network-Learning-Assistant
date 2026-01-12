# PyTorch RAG Dataset - 02: Autograd et Rétropropagation

## Concept Fondamental: Automatic Differentiation

L'autograd est le cœur de PyTorch. Il trace automatiquement les opérations sur les tensors pour calculer les gradients sans code manuel.

### Comment fonctionne Autograd ?

PyTorch construit un **graphe de calcul dynamique** (computational graph) à la volée :

1. Quand tu crées un tensor avec `requires_grad=True`, PyTorch "écoute" toutes les opérations
2. Chaque opération crée un nœud dans le graphe
3. `backward()` parcourt le graphe en sens inverse pour calculer les dérivées (chaîne de dérivation)

### Activation de requires_grad

```python
import torch

# Créer un tensor qui track les gradients
x = torch.tensor([2.0, 3.0], requires_grad=True)

# Ou modifier un tensor existant
y = torch.randn(2, 3)
y.requires_grad = True

# Vérifier l'état
print(x.requires_grad)  # True
print(y.requires_grad)  # True

# Désactiver temporairement
with torch.no_grad():
    z = x * 2  # z n'aura pas requires_grad=True
```

### Construction du graphe de calcul

```python
x = torch.tensor([2.0], requires_grad=True)
y = torch.tensor([3.0], requires_grad=True)

# Operations créent des nœuds
z = x * y           # Opération 1
w = z + x           # Opération 2
loss = w.sum()      # Leaf node (final output)

# Visualiser le graphe (simplifié)
# x → (mul) ↘
#          z → (add) → w → (sum) → loss
# y → (mul) ↗
#          ↑ x → (add) ↗

print(f"loss.grad_fn: {loss.grad_fn}")  # <SumBackward0>
print(f"w.grad_fn: {w.grad_fn}")        # <AddBackward0>
print(f"z.grad_fn: {z.grad_fn}")        # <MulBackward0>
print(f"x.grad_fn: {x.grad_fn}")        # None (x est un leaf)
```

### Backward Pass et Computation des Gradients

```python
x = torch.tensor([2.0], requires_grad=True)
y = torch.tensor([3.0], requires_grad=True)

# Forward pass
z = x * y
w = z + x
loss = w.sum()

# Backward pass
loss.backward()

# Afficher les gradients
print(f"x.grad: {x.grad}")  # d(loss)/dx
print(f"y.grad: {y.grad}")  # d(loss)/dy

# Calcul manuel pour vérifier
# loss = w = z + x = (x*y) + x = x*y + x
# d(loss)/dx = y + 1 = 3 + 1 = 4 ✓
# d(loss)/dy = x = 2 ✓
```

### Graphe statique vs Dynamique

PyTorch utilise un graphe **dynamique** contrairement à TensorFlow 1.x :

```python
def forward(x, y):
    z = x * y
    w = z + x
    return w

x = torch.tensor([2.0], requires_grad=True)
y = torch.tensor([3.0], requires_grad=True)

# Le graphe est créé uniquement à l'exécution
w = forward(x, y)
w.backward()

# On peut réutiliser avec différentes valeurs
x2 = torch.tensor([5.0], requires_grad=True)
y2 = torch.tensor([7.0], requires_grad=True)
w2 = forward(x2, y2)  # Nouveau graphe créé automatiquement
```

Avantage : Débuggage plus facile, exécution conditionnelle possible.

## Pratique: Training Loop simple

```python
import torch
import torch.nn as nn

# 1. Données
X = torch.randn(100, 10)  # 100 samples, 10 features
y = torch.randn(100, 1)   # 100 labels

# 2. Modèle (juste une régression linéaire pour demo)
model = nn.Linear(10, 1)

# 3. Loss et optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# 4. Training loop
for epoch in range(10):
    # Forward pass
    y_pred = model(X)
    loss = criterion(y_pred, y)
    
    # Backward pass - IMPORTANT
    optimizer.zero_grad()   # Réinitialiser les gradients
    loss.backward()         # Calculer les nouveaux gradients
    optimizer.step()        # Mettre à jour les poids
    
    if (epoch + 1) % 2 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
```

### Pourquoi `optimizer.zero_grad()` ?

```python
# SANS zero_grad() - Gradients s'accumulent
x = torch.tensor([2.0], requires_grad=True)
optimizer = torch.optim.SGD([x], lr=0.01)

for i in range(3):
    y = x ** 2
    y.backward()
    # SANS optimizer.zero_grad(), x.grad s'accumule !
    print(f"Iter {i}: x.grad = {x.grad}")  # 4, 8, 12 !

# AVEC zero_grad() - Comportement correct
x = torch.tensor([2.0], requires_grad=True)
optimizer = torch.optim.SGD([x], lr=0.01)

for i in range(3):
    optimizer.zero_grad()  # Reset gradients
    y = x ** 2
    y.backward()
    print(f"Iter {i}: x.grad = {x.grad}")  # 4, 4, 4 ✓
```

## Contrôle du Graphe de Calcul

### torch.no_grad() pour l'inférence

```python
model = nn.Linear(10, 1)

# Inférence - pas besoin de gradients
with torch.no_grad():
    y_pred = model(X)
    # X.grad reste None, plus rapide et moins mémoire

# Ou pour une fonction entière
@torch.no_grad()
def inference(x):
    return model(x)
```

### detach() pour casser le graphe

```python
x = torch.tensor([2.0], requires_grad=True)
y = x * 3

# z reste attaché au graphe
z1 = y + 1
z1.backward()  # ✓ Fonctionne

# w détaché du graphe
w = y.detach() + 1
w.backward()  # Erreur ! w.requires_grad = False

# Cas d'usage: Progressive GAN, adversarial examples
z2 = y.detach() + 1
# z2 n'aura pas requires_grad=True même si y l'a
```

### retain_graph pour backward multiples

```python
x = torch.randn(1, requires_grad=True)
y = x ** 2
z = x ** 3

# Normalement, après backward(), le graphe est libéré
y.backward()
# z.backward()  # Erreur ! Graphe détruit

# Avec retain_graph=True
x = torch.randn(1, requires_grad=True)
y = x ** 2
z = x ** 3

y.backward(retain_graph=True)
z.backward()  # ✓ Fonctionne
```

## Pièges courants avec Autograd

### 1. In-place operations

```python
x = torch.tensor([2.0], requires_grad=True)
y = x * 2
y += 1  # Erreur ! In-place sur y qui a requires_grad=True

# Correct
y = y + 1
```

### 2. Integer types ne supportent pas requires_grad

```python
x = torch.tensor([1, 2, 3], dtype=torch.int32, requires_grad=True)
# RuntimeError: only Tensors of floating point dtype can require gradients
```

### 3. Gradient accumulation accidentelle

```python
for epoch in range(10):
    y = model(X)
    loss = criterion(y, y_true)
    loss.backward()
    # OUBLI: optimizer.zero_grad()
    optimizer.step()
    
# Les gradients s'accumulent, poids ne se mettent à jour correctement
```

### 4. Détacher des tensors par erreur

```python
x = torch.randn(1, requires_grad=True)
y = x.clone()  # Clone détache par défaut (ou garde requires_grad?)
z = y ** 2
z.backward()  # x.grad peut être None !

# Correct pour clone avec requires_grad
y = x.clone().detach().requires_grad_(True)
# Ou simplement
y = x.detach()
```

## Cas avancé: Gradients personnalisés

```python
class MyFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x ** 2
    
    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        return grad_output * 2 * x

# Utilisation
x = torch.randn(3, requires_grad=True)
y = MyFunction.apply(x)
y.sum().backward()
```

## Résumé: Pattern fondamental

```python
# 1. Forward
y = model(x)
loss = criterion(y, target)

# 2. Backward
optimizer.zero_grad()
loss.backward()

# 3. Update
optimizer.step()
```

C'est ce pattern que tu répèteras dans 99% de tes trainings PyTorch.
