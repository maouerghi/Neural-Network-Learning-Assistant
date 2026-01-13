## Pratique: Training Loop simple

``` python
import torch
import torch.nn as nn

# 1. Données
X = torch.randn(100, 10) # 100 samples, 10 features
y = torch.randn(100, 1) # 100 labels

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
 optimizer.zero_grad() # Réinitialiser les gradients
 loss.backward() # Calculer les nouveaux gradients
 optimizer.step() # Mettre à jour les poids
 
 if (epoch + 1) % 2 == 0:
 print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
```

### Pourquoi òptimizer.zero_grad()` ?

``` python
# SANS zero_grad() - Gradients s'accumulent
x = torch.tensor([2.0], requires_grad=True)
optimizer = torch.optim.SGD([x], lr=0.01)

for i in range(3):
 y = x ** 2
 y.backward()
 # SANS optimizer.zero_grad(), x.grad s'accumule !
 print(f"Iter {i}: x.grad = {x.grad}") # 4, 8, 12 !

# AVEC zero_grad() - Comportement correct
x = torch.tensor([2.0], requires_grad=True)
optimizer = torch.optim.SGD([x], lr=0.01)

for i in range(3):
 optimizer.zero_grad() # Reset gradients
 y = x ** 2
 y.backward()
 print(f"Iter {i}: x.grad = {x.grad}") # 4, 4, 4 ✓
```

## Contrôle du Graphe de Calcul

### torch.no_grad() pour l'inférence

``` python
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

``` python
x = torch.tensor([2.0], requires_grad=True)
y = x * 3

# z reste attaché au graphe
z1 = y + 1
z1.backward() # ✓ Fonctionne

# w détaché du graphe
w = y.detach() + 1
w.backward() # Erreur ! w.requires_grad = False

# Cas d'usage: Progressive GAN, adversarial examples
z2 = y.detach() + 1
# z2 n'aura pas requires_grad=True même si y l'a
```

### retain_graph pour backward multiples

``` python
x = torch.randn(1, requires_grad=True)
y = x ** 2
z = x ** 3

# Normalement, après backward(), le graphe est libéré
y.backward()
# z.backward() # Erreur ! Graphe détruit

# Avec retain_graph=True
x = torch.randn(1, requires_grad=True)
y = x ** 2
z = x ** 3

y.backward(retain_graph=True)
z.backward() # ✓ Fonctionne
```

## Pièges courants avec Autograd

### 1. In-place operations

``` python
x = torch.tensor([2.0], requires_grad=True)
y = x * 2
y += 1 # Erreur ! In-place sur y qui a requires_grad=True

# Correct
y = y + 1
```

### 2. Integer types ne supportent pas requires_grad

``` python
x = torch.tensor([1, 2, 3], dtype=torch.int32, requires_grad=True)
# RuntimeError: only Tensors of floating point dtype can require gradients
```

### 3. Gradient accumulation accidentelle

``` python
for epoch in range(10):
 y = model(X)
 loss = criterion(y, y_true)
 loss.backward()
 # OUBLI: optimizer.zero_grad()
 optimizer.step()
 
# Les gradients s'accumulent, poids ne se mettent à jour correctement
```

### 4. Détacher des tensors par erreur

``` python
x = torch.randn(1, requires_grad=True)
y = x.clone() # Clone détache par défaut (ou garde requires_grad?)
z = y ** 2
z.backward() # x.grad peut être None !

# Correct pour clone avec requires_grad
y = x.clone().detach().requires_grad_(True)
# Ou simplement
y = x.detach()
```

## Cas avancé: Gradients personnalisés

``` python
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