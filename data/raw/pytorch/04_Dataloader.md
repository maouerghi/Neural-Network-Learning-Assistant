# PyTorch RAG Dataset - 04: DataLoader et Preprocessing

## Dataset et DataLoader

PyTorch sépare la logique de chargement données et le batching. C'est crucial pour scalabilité.

### Créer un Dataset personnalisé

```python
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class CustomDataset(Dataset):
    def __init__(self, X, y, transform=None):
        self.X = X  # Features
        self.y = y  # Labels
        self.transform = transform
    
    def __len__(self):
        """Nombre total d'exemples"""
        return len(self.X)
    
    def __getitem__(self, idx):
        """Retourner 1 exemple à l'index idx"""
        x = self.X[idx]
        y = self.y[idx]
        
        if self.transform:
            x = self.transform(x)
        
        return x, y

# Utilisation
X = np.random.randn(1000, 10)
y = np.random.randint(0, 2, 1000)

dataset = CustomDataset(X, y)
print(len(dataset))      # 1000
sample_x, sample_y = dataset[0]
print(sample_x.shape, sample_y)
```

### DataLoader: Batching et Shuffling

```python
from torch.utils.data import DataLoader

dataset = CustomDataset(X, y)

# Créer un dataloader
dataloader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,        # Mélanger les données
    num_workers=4,       # Charger en parallèle
    pin_memory=True      # Pour GPU (CPU → GPU plus rapide)
)

# Itérer sur les batches
for batch_idx, (X_batch, y_batch) in enumerate(dataloader):
    print(f"Batch {batch_idx}: X shape {X_batch.shape}, y shape {y_batch.shape}")
    # X_batch shape torch.Size([32, 10])
    # y_batch shape torch.Size([32])
    
    # Forward pass...
    if batch_idx == 2:
        break
```

### Paramètres clés du DataLoader

```python
DataLoader(
    dataset,
    batch_size=32,       # Nombre d'exemples par batch
    shuffle=True,        # Mélanger au début de chaque epoch (important!)
    num_workers=4,       # Processus pour data loading parallèle
    pin_memory=True,     # Utile pour GPU, ralentit CPU
    drop_last=False,     # Drop dernier batch incomplet?
    persistent_workers=True,  # Garder workers actifs (plus rapide)
)

# Cas spécial: Validation data (jamais shuffle)
val_dataloader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False,       # Pas de shuffle !
    num_workers=4
)
```

## Datasets intégrés PyTorch

```python
import torchvision
from torchvision import transforms

# Images MNIST
mnist_train = torchvision.datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

# CIFAR-10
cifar10 = torchvision.datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2023, 0.1994, 0.2010)
        )
    ])
)

# ImageNet (très gros)
imagenet = torchvision.datasets.ImageNet(
    root='./data',
    split='train',
    transform=transforms.ToTensor()
)

train_loader = DataLoader(mnist_train, batch_size=64, shuffle=True)
```

## Preprocessing et Transformations

### Transformations pour images

```python
from torchvision import transforms

# Data augmentation pour training
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),   # Crop aléatoire
    transforms.RandomHorizontalFlip(),      # Flip horizontal 50%
    transforms.RandomRotation(15),          # Rotation aléatoire
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # Couleurs
    transforms.ToTensor(),                  # Convertir en tensor
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],        # ImageNet mean
        std=[0.229, 0.224, 0.225]          # ImageNet std
    )
])

# Pour validation (pas d'augmentation)
val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
```

### Custom transforms

```python
class RandomNoise:
    """Ajouter du bruit gaussien"""
    def __init__(self, std=0.1):
        self.std = std
    
    def __call__(self, img):
        noise = torch.randn_like(img) * self.std
        return img + noise

class Normalize:
    """Normaliser custom"""
    def __init__(self, mean, std):
        self.mean = torch.tensor(mean).reshape(1, 1, 3)
        self.std = torch.tensor(std).reshape(1, 1, 3)
    
    def __call__(self, img):
        img = img.float()
        return (img - self.mean) / self.std

# Utilisation
transform = transforms.Compose([
    transforms.ToTensor(),
    RandomNoise(std=0.05),
    Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
```

## Train/Val/Test Split

```python
from torch.utils.data import random_split

# Dataset complet
full_dataset = CustomDataset(X, y)

# Split 70/15/15
train_size = int(0.7 * len(full_dataset))
val_size = int(0.15 * len(full_dataset))
test_size = len(full_dataset) - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(
    full_dataset,
    [train_size, val_size, test_size]
)

# DataLoaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
```

## Training Loop Complète avec DataLoaders

```python
import torch
import torch.nn as nn
from torch.optim import Adam

model = nn.Linear(10, 2)
criterion = nn.CrossEntropyLoss()
optimizer = Adam(model.parameters(), lr=0.001)

train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

# Training
model.train()
for epoch in range(10):
    total_loss = 0
    for batch_idx, (X_batch, y_batch) in enumerate(train_loader):
        # Forward
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        if (batch_idx + 1) % 10 == 0:
            print(f"Epoch {epoch}, Batch {batch_idx}: Loss {loss:.4f}")
    
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch} Average Loss: {avg_loss:.4f}")

# Validation
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for X_batch, y_batch in val_loader:
        y_pred = model(X_batch)
        _, predicted = torch.max(y_pred, 1)
        total += y_batch.size(0)
        correct += (predicted == y_batch).sum().item()

accuracy = correct / total
print(f"Validation Accuracy: {accuracy:.4f}")
```

## Sampler pour cas spéciaux

### Weighted Random Sampler (classes déséquilibrées)

```python
from torch.utils.data import WeightedRandomSampler

# Calculer poids (inverse de fréquence de classe)
class_counts = np.bincount(y)  # [num_class_0, num_class_1, ...]
weights = 1.0 / class_counts[y]  # Plus grand poids pour classe rare

sampler = WeightedRandomSampler(
    weights=weights,
    num_samples=len(y),
    replacement=True
)

# Utiliser le sampler
balanced_loader = DataLoader(
    dataset,
    batch_size=32,
    sampler=sampler  # Ne pas utiliser shuffle=True avec sampler!
)
```

### Sequential Sampler (pas de mélange)

```python
from torch.utils.data import SequentialSampler

sequential_loader = DataLoader(
    dataset,
    batch_size=32,
    sampler=SequentialSampler(dataset)
)
```

## Collate Function (batching custom)

```python
def custom_collate_fn(batch):
    """
    Personnaliser comment les exemples sont combinés en batch
    Utile pour sequences de longueurs variables
    """
    # batch est une liste de (X, y) tuples
    X_list, y_list = zip(*batch)
    
    # Padding pour sequences
    max_len = max(len(x) for x in X_list)
    X_padded = []
    for x in X_list:
        padded = torch.zeros(max_len)
        padded[:len(x)] = torch.tensor(x)
        X_padded.append(padded)
    
    X_batch = torch.stack(X_padded)
    y_batch = torch.tensor(y_list)
    
    return X_batch, y_batch

loader = DataLoader(
    dataset,
    batch_size=32,
    collate_fn=custom_collate_fn
)
```

## Performance Tips

```python
# 1. DataLoader efficace
dataloader = DataLoader(
    dataset,
    batch_size=128,           # Batch size grand
    shuffle=True,
    num_workers=8,            # Paralléliser le chargement
    pin_memory=True,          # Optimiser CPU→GPU transfer
    prefetch_factor=2,        # Cache 2 batches ahead
    persistent_workers=True   # Garder workers chauds
)

# 2. Données en RAM si possible
X = torch.from_numpy(np.load('X.npy')).pin_memory()
y = torch.from_numpy(np.load('y.npy')).pin_memory()
# Puis créer Dataset dessus

# 3. Réduire IO
# Prétraiter et sauvegarder en format efficace (.pt)
torch.save(processed_data, 'data.pt')
```

## Pièges courants

### 1. shuffle=True en validation

```python
# MAUVAIS
val_loader = DataLoader(val_dataset, shuffle=True)

# BON
val_loader = DataLoader(val_dataset, shuffle=False)
```

### 2. num_workers trop grand

```python
# Si num_workers > CPU cores, ralentit
# Bonne pratique
loader = DataLoader(dataset, num_workers=min(4, num_cpus))
```

### 3. Oublier de converter en tensor

```python
class BadDataset(Dataset):
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]  # Retourne numpy !

class GoodDataset(Dataset):
    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), torch.tensor(self.y[idx])
```
