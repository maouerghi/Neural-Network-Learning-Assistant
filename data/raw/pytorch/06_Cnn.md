# PyTorch RAG Dataset - 06: CNN et Computer Vision

## Couches Convolutionnelles

### Conv2d: La couche fondamentale

```python
import torch
import torch.nn as nn

# Conv2d(in_channels, out_channels, kernel_size, stride, padding)
conv = nn.Conv2d(
    in_channels=3,      # RGB image
    out_channels=64,    # 64 filtres
    kernel_size=3,      # 3x3 kernel
    stride=1,           # Pas de stride
    padding=1           # "same" padding
)

# Input: (batch, 3, 32, 32)
x = torch.randn(4, 3, 32, 32)
y = conv(x)
# Output: (batch, 64, 32, 32)

# Avec stride=2 et padding=0
conv2 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=0)
y2 = conv2(x)
# Output: (batch, 64, 15, 15)  # Réduction spatial

# Dilation (dilated convolution, utile pour champs réceptifs larges)
conv_dilated = nn.Conv2d(3, 64, kernel_size=3, padding=1, dilation=2)
```

### Calcul des dimensions

```
H_out = (H_in + 2*padding - dilation*(kernel_size-1) - 1) / stride + 1
W_out = (W_in + 2*padding - dilation*(kernel_size-1) - 1) / stride + 1

Exemple: H_in=32, kernel=3, padding=1, stride=1
H_out = (32 + 2 - 1 - 1) / 1 + 1 = 32 (same)

Exemple: H_in=32, kernel=3, padding=0, stride=2
H_out = (32 + 0 - 1 - 1) / 2 + 1 = 15 (down)
```

### Pooling

```python
# Max pooling
maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
# (batch, 64, 32, 32) → (batch, 64, 16, 16)

# Average pooling
avgpool = nn.AvgPool2d(kernel_size=2, stride=2)

# Global average pooling (avant classification)
global_avg = nn.AdaptiveAvgPool2d(output_size=1)
# (batch, 64, 32, 32) → (batch, 64, 1, 1) → flatten → (batch, 64)
```

## Architecture CNN simple: LeNet

```python
class LeNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        
        # Feature extraction
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)        # (1, 28, 28) → (6, 24, 24)
        self.pool = nn.MaxPool2d(2, 2)                     # (6, 24, 24) → (6, 12, 12)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)       # (6, 12, 12) → (16, 8, 8)
                                                            # → (16, 4, 4) après pool
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)
    
    def forward(self, x):
        # Layer 1
        x = self.conv1(x)
        x = torch.relu(x)
        x = self.pool(x)
        
        # Layer 2
        x = self.conv2(x)
        x = torch.relu(x)
        x = self.pool(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.fc2(x)
        x = torch.relu(x)
        x = self.fc3(x)
        
        return x

model = LeNet()
x = torch.randn(4, 1, 28, 28)
y = model(x)
print(y.shape)  # (4, 10)
```

## Modern Architecture: ResNet Block

```python
class ConvBlock(nn.Module):
    """Conv → BatchNorm → ReLU"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, 
                            stride=stride, padding=kernel_size//2)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class ResNetBlock(nn.Module):
    """Bloc résiduel"""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, out_channels, stride=stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels)
        )
        
        # Skip connection
        self.skip = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        identity = self.skip(x)
        
        out = self.conv1(x)
        out = self.conv2(out)
        
        out = out + identity
        out = self.relu(out)
        return out

# Test
block = ResNetBlock(64, 128, stride=2)
x = torch.randn(4, 64, 32, 32)
y = block(x)
print(y.shape)  # (4, 128, 16, 16)
```

## Transfer Learning avec Modèles Pré-entraînés

```python
import torchvision.models as models

# Charger un modèle pré-entraîné sur ImageNet
resnet50 = models.resnet50(pretrained=True)

# Option 1: Fine-tuning (adapter all layers)
for param in resnet50.parameters():
    param.requires_grad = True

# Remplacer dernière couche
num_ftrs = resnet50.fc.in_features
resnet50.fc = nn.Linear(num_ftrs, num_classes=10)

# Option 2: Feature extraction (geler backbone)
for param in resnet50.parameters():
    param.requires_grad = False  # Geler tous les poids

# Ajouter custom head
resnet50.fc = nn.Linear(num_ftrs, num_classes=10)
# Seulement fc a requires_grad=True maintenant

# Training avec lr différents
optimizer = optim.SGD([
    {'params': resnet50.fc.parameters(), 'lr': 0.01},  # Nouvel head, lr haut
    {'params': resnet50.conv1.parameters(), 'lr': 0.001}  # Vieux poids, lr bas
])
```

## Data Augmentation pour Vision

```python
from torchvision import transforms

# Augmentation aggressive pour training
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomPerspective(distortion_scale=0.2),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Pas d'augmentation pour validation/test
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Auto augmentation (plus sophistiqué)
auto_transform = transforms.Compose([
    transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
```

## Evaluation Vision: Metrics

```python
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import numpy as np

def evaluate_classification(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            y_pred = model(X_batch)
            _, predicted = torch.max(y_pred, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    cm = confusion_matrix(all_labels, all_preds)
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'confusion_matrix': cm
    }

# Utilisation
metrics = evaluate_classification(model, val_loader, device)
print(f"Accuracy: {metrics['accuracy']:.4f}")
print(f"F1 Score: {metrics['f1']:.4f}")
```

## Multi-GPU avec DataParallel

```python
model = LeNet()

# Simple multi-GPU
if torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)

model.to('cuda')

# Note: DataParallel rajoute '.module' au chemin des params
# Pour charger un checkpoint:
state_dict = torch.load('model.pth')
model.module.load_state_dict(state_dict)  # Ou sans DataParallel d'abord
```

## Visualisation de Feature Maps

```python
import matplotlib.pyplot as plt

def visualize_feature_maps(model, x, layer_name):
    """Extraire et visualiser les feature maps"""
    activations = []
    
    def hook(module, input, output):
        activations.append(output.detach())
    
    # Attacher un hook à une couche
    layer = dict(model.named_modules())[layer_name]
    hook_handle = layer.register_forward_hook(hook)
    
    # Forward pass
    model(x)
    
    # Détacher le hook
    hook_handle.remove()
    
    # Visualiser
    features = activations[0][0].cpu()  # (out_channels, H, W)
    
    fig, axes = plt.subplots(8, 8, figsize=(12, 12))
    for i, ax in enumerate(axes.flat):
        if i < features.shape[0]:
            ax.imshow(features[i].numpy(), cmap='gray')
        ax.axis('off')
    
    plt.show()

# Utilisation
x = torch.randn(1, 3, 32, 32)
visualize_feature_maps(model, x, 'conv1')
```

## Pièges courants

### 1. Oublier de normaliser les images

```python
# MAUVAIS - Images dans [0, 255]
transform = transforms.ToTensor()
# ToTensor() divise par 255 mais pas de normalize

# BON
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])  # ImageNet stats
])
```

### 2. Différente augmentation train/val

```python
# MAUVAIS
transform = transforms.Compose([
    transforms.RandomCrop(32),  # Training et validation !
    transforms.ToTensor(),
    transforms.Normalize(...)
])

train_loader = DataLoader(train_dataset, transform=transform)
val_loader = DataLoader(val_dataset, transform=transform)  # Même transform

# BON
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(...)
])

val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(...)
])

train_loader = DataLoader(train_dataset, transform=train_transform)
val_loader = DataLoader(val_dataset, transform=val_transform)
```

### 3. Input channels mismatch

```python
# MAUVAIS - Chaîner modèles RGB+Gray
model_rgb = models.resnet50()  # Expect 3 channels
model_gray = models.resnet50(pretrained=True)  # Expect 3 channels mais train sur gray

x = torch.randn(4, 1, 224, 224)  # 1 channel
y = model_gray(x)  # RuntimeError!

# BON - Convertir channels
x_rgb = x.repeat(1, 3, 1, 1)  # (4, 1, 224, 224) → (4, 3, 224, 224)
y = model_gray(x_rgb)
```
