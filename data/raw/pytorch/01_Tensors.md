# PyTorch RAG Dataset - 01: Tensors et Opérations de Base

## Concept Fondamental: Les Tensors

Un tensor est la structure de données centrale de PyTorch. C'est essentiellement un tableau multidimensionnel optimisé pour les calculs GPU.

### Différences clés avec NumPy

Les tensors PyTorch offrent plusieurs avantages sur NumPy pour le Deep Learning :
- Calculs GPU natifs avec `.to(device)`
- Graphe de calcul automatique pour la rétropropagation
- Optimisé pour les opérations de différenciation

### Création de Tensors

**Basiques :**
```python
import torch

# À partir de listes
x = torch.tensor([1, 2, 3])  # 1D tensor

# Initialiseurs courants
zeros = torch.zeros(2, 3)      # Matrice de zéros
ones = torch.ones(2, 3)        # Matrice de uns
random = torch.randn(2, 3)     # Gaussian N(0,1)
uniform = torch.rand(2, 3)     # Uniforme [0,1)
arange = torch.arange(0, 10)   # Comme range()
linspace = torch.linspace(0, 1, 5)  # 5 points entre 0 et 1
```

**Types de données (dtypes) :**
```python
# Par défaut float32, mais tu peux spécifier
x_float = torch.tensor([1, 2, 3], dtype=torch.float32)
x_int = torch.tensor([1, 2, 3], dtype=torch.int64)
x_double = torch.tensor([1, 2, 3], dtype=torch.float64)

# Conversion
x.float()      # → float32
x.double()     # → float64
x.int()        # → int32
x.long()       # → int64
x.half()       # → float16 (utile pour GPU memory)
```

### Propriétés essentielles

```python
x = torch.randn(3, 4, 5)

x.shape        # torch.Size([3, 4, 5])
x.dtype        # torch.float32
x.device       # device(type='cpu')
x.requires_grad  # False par défaut
```

## Opérations sur Tensors

### Opérations Élémentaires

```python
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([4.0, 5.0, 6.0])

# Opérations élément par élément
z = x + y           # Addition
z = x - y           # Soustraction
z = x * y           # Multiplication élément par élément
z = x / y           # Division

# Réduction
sum_x = x.sum()     # Somme totale
mean_x = x.mean()   # Moyenne
max_x = x.max()     # Maximum
prod_x = x.prod()   # Produit
```

### Opérations matricielles

```python
A = torch.randn(3, 4)
B = torch.randn(4, 5)

# Multiplication matricielle
C = torch.matmul(A, B)  # Shape: (3, 5)
C = A @ B               # Syntaxe raccourcie (Python 3.5+)

# Transpose
At = A.t()              # 2D only
At = A.transpose(0, 1)  # N-D

# Broadcast
x = torch.randn(3, 1)
y = torch.randn(1, 4)
z = x + y               # Shape: (3, 4) grâce au broadcasting
```

### Reshaping et Permutation

```python
x = torch.randn(2, 3, 4)

# Reshape
x_flat = x.reshape(-1)      # Flatten to 1D, -1 = inferred
x_reshaped = x.reshape(6, 4)  # New shape

# View (même mémoire, pas de copie)
x_view = x.view(6, 4)

# Transpose/Permute
x_perm = x.permute(2, 0, 1)  # Nouvelle shape: (4, 2, 3)

# Squeeze/Unsqueeze
x = torch.randn(1, 3, 1, 4)
x_squeezed = x.squeeze()       # Retire dims size 1 → (3, 4)
x_squeezed_dim = x.squeeze(0)  # Retire dim 0 si size=1 → (3, 1, 4)
x_unsqueezed = x.unsqueeze(0)  # Ajoute dimension → (1, 1, 3, 1, 4)
```

## Indexing et Slicing

```python
x = torch.randn(3, 4, 5)

# Slicing standard
x[0]              # Première "ligne" → shape (4, 5)
x[0, 1]           # Element [0, 1] → shape (5,)
x[0, 1, 2]        # Element scalar

# Slicing avancé
x[1:3]            # Rows 1-2 → shape (2, 4, 5)
x[:, 0:2, :]      # Colonnes 0-1 pour toutes les autres dims

# Boolean indexing
mask = x[:, 0, 0] > 0
selected = x[mask]  # Éléments où condition est True

# Fancy indexing
indices = torch.tensor([0, 2])
x[indices]        # Rows 0 et 2
```

## Pratique Intermediate: Opérations combinées

### Exemple: Normalisation (Mean-Std)

```python
# Données brutes
x = torch.randn(100, 10)

# Calcul stats
mean = x.mean(dim=0, keepdim=True)    # Shape: (1, 10)
std = x.std(dim=0, keepdim=True)      # Shape: (1, 10)

# Normalisation
x_normalized = (x - mean) / (std + 1e-8)

# Vérification
print(f"Mean: {x_normalized.mean(dim=0).mean():.6f}")  # ~0
print(f"Std: {x_normalized.std(dim=0).mean():.6f}")    # ~1
```

### Exemple: Batch Processing avec Broadcasting

```python
# Batch de 32 images 3x32x32
images = torch.randn(32, 3, 32, 32)

# Appliquer même transformation à chaque image
# Normaliser par channel (ImageNet stats)
mean = torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)

normalized = (images - mean) / std
# Shape reste (32, 3, 32, 32) grâce au broadcasting
```

## Points clés à retenir

- **View vs Reshape** : view() ne copie pas si possible, reshape() peut copier
- **In-place operations** : `.add_()`, `.mul_()` modifient le tensor directement (plus rapide, moins mémoire mais attention aux gradients)
- **Broadcasting** : PyTorch étend automatiquement les dimensions pour match les opérations
- **dtype mismatch** : Erreur courante, assure que tensors ont le même type avant opération
- **Device mismatch** : Tous les tensors d'une operation doivent être sur le même device (CPU ou GPU)

## Pièges courants

1. **In-place pendant le gradient** :
```python
x = torch.tensor([1.0, 2.0], requires_grad=True)
x += 1  # Erreur ! In-place incompatible avec requires_grad=True
x = x + 1  # ✓ Correct
```

2. **Dimension implicite**:
```python
x = torch.randn(3)
y = torch.randn(3, 1)
z = x + y  # Broadcasting silencieux → (3, 3)
# Attention, pas (3, 3) mais plutôt unexpected behavior
```
