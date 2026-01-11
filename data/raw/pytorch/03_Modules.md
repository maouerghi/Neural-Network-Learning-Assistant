# PyTorch RAG Dataset - 03: Neural Networks et Modules

## Concept Fondamental: nn.Module

`nn.Module` est la classe de base pour tous les modèles PyTorch. Elle gère automatiquement :
- Les paramètres entraînables
- L'état du modèle (training vs evaluation)
- Le mouvement vers GPU/CPU
- La sauvegarde/chargement

### Structure d'un Module simple

```python
import torch
import torch.nn as nn

class SimpleNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNet, self).__init__()
        
        # Définir les couches
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        # Définir le flow computationnel
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# Utilisation
model = SimpleNet(input_size=10, hidden_size=64, output_size=2)
x = torch.randn(32, 10)  # Batch de 32 samples
output = model(x)        # Appel forward() automatiquement
print(output.shape)      # torch.Size([32, 2])
```

### Points clés

1. **`super().__init__()`** - Initialise la classe parent
2. **`self.couches`** - Les couches sont des attributs de la classe
3. **`forward()`** - Définit comment les données circulent
4. **Appel** - `model(x)` appelle automatiquement `forward(x)`

## Couches courantes (nn.*)

### Couches linéaires

```python
# Affine/Linear
fc = nn.Linear(in_features=10, out_features=20)
# Input: (batch, 10) → Output: (batch, 20)

# Identity (pas de transformation)
identity = nn.Identity()

# Lazy initialization (déduit in_features)
lazy_fc = nn.LazyLinear(out_features=20)
x = torch.randn(32, 10)
y = lazy_fc(x)  # In_features déduit = 10
```

### Activations

```python
# ReLU
relu = nn.ReLU()
# Variantes: LeakyReLU, ELU, GELU, etc.

# Softmax (pour classification)
softmax = nn.Softmax(dim=1)  # Sur dimension 1

# Sigmoid (pour binary classification)
sigmoid = nn.Sigmoid()

# Tanh
tanh = nn.Tanh()

# GELU (très populaire en transformers)
gelu = nn.GELU()

# SiLU/Swish (utilisé en modern architectures)
silu = nn.SiLU()
```

### Dropout pour régularisation

```python
# Dropout classique
dropout = nn.Dropout(p=0.5)  # 50% des neurones désactivés
# Important: Désactivé automatiquement en eval mode

# Dropout variantes
dropout_2d = nn.Dropout2d(p=0.5)  # Pour images (CNN)
alpha_dropout = nn.AlphaDropout(p=0.5)  # Pour SELU

# Utilisation dans forward
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 64)
        self.dropout = nn.Dropout(p=0.3)
        self.fc2 = nn.Linear(64, 10)
    
    def forward(self, x):
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.dropout(x)  # Actif en train, inactif en eval
        x = self.fc2(x)
        return x
```

### Batch Normalization

```python
# Pour couches fully-connected
bn1d = nn.BatchNorm1d(num_features=64)

# Pour images (CNN)
bn2d = nn.BatchNorm2d(num_channels=64)

# For 3D (par ex. vidéo)
bn3d = nn.BatchNorm3d(num_channels=64)

# Utilisation
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 10)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)  # Applique batch norm
        x = torch.relu(x)
        x = self.fc2(x)
        return x
```

## Modèles Plus Complexes: Réseau Résiduel (ResNet style)

```python
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 
                               kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 
                               kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Connexion skip
        self.skip = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 
                         kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        identity = self.skip(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = torch.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Connexion résiduelle
        out = out + identity
        out = torch.relu(out)
        return out

# Test
block = ResidualBlock(64, 64)
x = torch.randn(4, 64, 32, 32)
y = block(x)
print(y.shape)  # torch.Size([4, 64, 32, 32])
```

## Training vs Evaluation Mode

```python
model = nn.Linear(10, 5)
dropout = nn.Dropout(0.5)
bn = nn.BatchNorm1d(5)

# Training mode
model.train()
x = torch.randn(32, 10)

y1 = model(x)  # Comportement normal

# Evaluation mode
model.eval()
with torch.no_grad():
    y2 = model(x)

# Différences:
# - Dropout: Désactivé (all units actifs)
# - BatchNorm: Utilise mean/std non-batch au lieu de batch stats
# - Modèles stochastiques: Comportement déterministe
```

### Pourquoi c'est important

```python
# MAUVAIS - Gradients calculés en eval mode
model.eval()
x = torch.randn(32, 10, requires_grad=True)
y = model(x)
loss = criterion(y, target)
loss.backward()  # Gradients calculés avec dropout désactivé !

# BON - Gradients en train mode
model.train()
y = model(x)
loss = criterion(y, target)
loss.backward()  # Gradients corrects avec dropout actif

# Et evaluation sans gradients
model.eval()
with torch.no_grad():
    val_pred = model(val_data)
```

## Sequential pour modèles simples

```python
# Au lieu d'une classe complète
model = nn.Sequential(
    nn.Linear(10, 64),
    nn.BatchNorm1d(64),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(64, 64),
    nn.BatchNorm1d(64),
    nn.ReLU(),
    nn.Linear(64, 10)
)

x = torch.randn(32, 10)
y = model(x)
```

Limitation: Difficile pour architectures complexes ou avec branchements.

## Gestion des paramètres

```python
model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Linear(64, 10)
)

# Accéder aux paramètres
for param in model.parameters():
    print(param.shape)

# Ou nommés
for name, param in model.named_parameters():
    print(f"{name}: {param.shape}")
    # linear.0.weight, linear.0.bias, linear.2.weight, linear.2.bias

# Filtrer par critère
trainable_params = [p for p in model.parameters() if p.requires_grad]

# Geler certains paramètres
for param in model[0].parameters():  # Couche 0
    param.requires_grad = False
```

## Sauvegarde et Chargement

```python
model = SimpleNet(10, 64, 2)

# Sauvegarder state_dict (recommandé)
torch.save(model.state_dict(), 'model.pth')

# Charger
model = SimpleNet(10, 64, 2)
model.load_state_dict(torch.load('model.pth'))

# Ou sauvegarder le modèle entier (moins portable)
torch.save(model, 'model_full.pth')
model = torch.load('model_full.pth')

# En production
model.eval()
with torch.no_grad():
    predictions = model(test_data)
```

## Pièges courants

### 1. Oublier de changer en eval mode

```python
# MAUVAIS
predictions = model(test_data)

# BON
model.eval()
with torch.no_grad():
    predictions = model(test_data)
```

### 2. Paramètres non enregistrés

```python
# MAUVAIS - self.weight ne sera pas dans parameters()
class BadNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.randn(10, 10)  # Pas de paramètre !
    
    def forward(self, x):
        return x @ self.weight

# BON - Utiliser nn.Parameter
class GoodNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(10, 10))
    
    def forward(self, x):
        return x @ self.weight
```

### 3. Dataparallel avec batch norm

```python
# Multi-GPU training avec batch norm
model = nn.DataParallel(model)

# BatchNorm calcule les stats par GPU, pas globalement !
# Mieux: Utiliser DistributedDataParallel en production
```
