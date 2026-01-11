# PyTorch RAG Dataset - 08: Debugging et Best Practices

## Debugging: Problèmes courants et solutions

### 1. CUDA Out Of Memory (OOM)

```python
# DIAGNOSTIC: Identifier le problème
import torch
print(torch.cuda.memory_allocated() / 1024**3)  # GB utilisé

# Solutions (par ordre)

# A. Réduire batch_size
batch_size = 64  # Essayer 32, 16, 8

# B. Réduire model size
model = SimpleNet(hidden_size=128)  # Au lieu de 512

# C. Mixed precision training (float16)
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for epoch in range(num_epochs):
    for X_batch, y_batch in train_loader:
        with autocast():  # Compute en float16
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
        
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        scaler.step(optimizer)
        scaler.update()

# D. Gradient checkpointing (réduire memory au coût de compute)
model = nn.Sequential(
    nn.Linear(1000, 1000),
    nn.ReLU(),
    nn.Linear(1000, 1000),
)

# Recalcul pendant backward au lieu de stocker
from torch.utils.checkpoint import checkpoint
y = checkpoint(model, x)

# E. Empty cache
torch.cuda.empty_cache()
```

### 2. NaN ou Inf dans Loss

```python
# DIAGNOSTIC
print(loss.item())  # Inf ou nan?

# Solutions

# A. Learning rate trop élevé
optimizer = optim.Adam(model.parameters(), lr=1e-5)  # Réduire

# B. Données non normalisées
x = (x - x.mean()) / (x.std() + 1e-8)  # Normaliser

# C. Gradient explosion
nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# D. Vérifier les poids initiaux
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

model.apply(init_weights)

# E. Utiliser dtype float64 pour debugging
x = x.double()
model = model.double()
```

### 3. Gradient None ou Mismatch

```python
# Problème: Certains paramètres n'ont pas gradients

# DIAGNOSTIC
for name, param in model.named_parameters():
    if param.grad is None:
        print(f"No gradient for {name}")

# Causes et solutions

# A. Paramètre non attaché au graphe
# MAUVAIS
weight = torch.randn(10, 10)  # Pas de requires_grad
y = x @ weight

# BON
weight = nn.Parameter(torch.randn(10, 10))  # Ou requires_grad=True

# B. Backward pas appelé
# MAUVAIS
y = model(x)
loss = criterion(y, target)
# Oublié loss.backward()

# BON
loss.backward()

# C. Gradient de tensors détachés
# MAUVAIS
x = torch.randn(10, requires_grad=True)
y = x.detach() ** 2
y.backward()  # RuntimeError

# BON
y = x ** 2  # Sans detach
y.backward()

# D. In-place operations
# MAUVAIS
x = torch.randn(10, requires_grad=True)
x += 1  # In-place
y = x ** 2
y.backward()  # RuntimeError

# BON
x = x + 1  # Non in-place
```

### 4. Device Mismatch (CPU vs GPU)

```python
# MAUVAIS
model = model.to('cuda')
x = torch.randn(4, 10)  # CPU
y = model(x)  # RuntimeError: Expected all tensors to be on same device

# BON
x = x.to('cuda')
y = model(x)

# Ou automatique
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
x = x.to(device)
y = model(x)

# Debugging device mismatch
for param in model.parameters():
    print(f"Param device: {param.device}")
    
for buffer in model.buffers():
    print(f"Buffer device: {buffer.device}")
```

## Debugging avancé

### Tensor Hooks pour inspecter intermediate values

```python
activations = {}

def get_activation(name):
    def hook(model, input, output):
        activations[name] = output.detach()
    return hook

# Attacher hooks
model.fc1.register_forward_hook(get_activation('fc1'))
model.fc2.register_forward_hook(get_activation('fc2'))

# Forward pass
x = torch.randn(4, 10)
y = model(x)

# Inspecter activations
print(activations['fc1'].mean())
print(activations['fc2'].min())

# Visualiser distribution
import matplotlib.pyplot as plt

for name, activation in activations.items():
    plt.hist(activation.cpu().numpy().flatten(), bins=50)
    plt.title(f"Activation distribution: {name}")
    plt.show()
```

### Gradient Debugging

```python
# Inspecter gradients après backward
x = torch.randn(4, 10, requires_grad=True)
y = model(x)
loss = criterion(y, target)
loss.backward()

# Magnitude des gradients
print(x.grad.abs().mean())  # Devrait être ~1e-3 (pas trop grand/petit)

# Vérifier si gradients changent
initial_grad = model.fc1.weight.grad.clone()

# ... plus d'iterations ...

final_grad = model.fc1.weight.grad.clone()
grad_change = (initial_grad - final_grad).abs().mean()
print(f"Gradient change: {grad_change}")
```

### Vérifier les valeurs en forward pass

```python
class DebugModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 64)
        self.fc2 = nn.Linear(64, 10)
    
    def forward(self, x):
        print(f"Input: mean={x.mean():.6f}, std={x.std():.6f}")
        
        x = self.fc1(x)
        print(f"After fc1: mean={x.mean():.6f}, std={x.std():.6f}")
        
        x = torch.relu(x)
        print(f"After relu: mean={x.mean():.6f}, std={x.std():.6f}")
        
        x = self.fc2(x)
        print(f"After fc2: mean={x.mean():.6f}, std={x.std():.6f}")
        
        return x

# Run
model = DebugModel()
x = torch.randn(4, 10)
y = model(x)
```

## Best Practices

### 1. Structure de Projet

```
project/
├── data/
│   ├── raw/
│   ├── processed/
│   └── download.py
├── models/
│   ├── __init__.py
│   ├── cnn.py
│   ├── rnn.py
│   └── utils.py
├── training/
│   ├── __init__.py
│   ├── trainer.py
│   └── callbacks.py
├── notebooks/
│   └── exploratory.ipynb
├── configs/
│   ├── default.yaml
│   └── training.yaml
├── train.py
├── evaluate.py
├── requirements.txt
└── README.md
```

### 2. Configuration Management

```python
# config.yaml
model:
  type: "ResNet50"
  pretrained: true
  hidden_size: 128

training:
  batch_size: 32
  learning_rate: 0.001
  num_epochs: 100
  optimizer: "AdamW"

data:
  path: "./data"
  train_split: 0.8
  val_split: 0.1

# train.py
import yaml

with open('configs/training.yaml') as f:
    config = yaml.safe_load(f)

batch_size = config['training']['batch_size']
learning_rate = config['training']['learning_rate']
```

### 3. Checkpoint et Resume Training

```python
def save_checkpoint(model, optimizer, scheduler, epoch, metrics, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'metrics': metrics,
    }, path)

def load_checkpoint(model, optimizer, scheduler, path):
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    return checkpoint['epoch'], checkpoint['metrics']

# Utilisation
best_val_loss = float('inf')
start_epoch = 0

if os.path.exists('checkpoint.pth'):
    start_epoch, metrics = load_checkpoint(model, optimizer, scheduler, 'checkpoint.pth')
    best_val_loss = metrics['val_loss']

for epoch in range(start_epoch, num_epochs):
    train_loss = train_one_epoch(...)
    val_loss = evaluate(...)
    
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        save_checkpoint(model, optimizer, scheduler, epoch, 
                       {'train_loss': train_loss, 'val_loss': val_loss},
                       'checkpoint.pth')
```

### 4. Logging avec TensorBoard

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('runs/experiment1')

for epoch in range(num_epochs):
    # Training
    train_loss = train_one_epoch(...)
    
    # Validation
    val_loss = evaluate(...)
    
    # Logging
    writer.add_scalar('Loss/train', train_loss, epoch)
    writer.add_scalar('Loss/val', val_loss, epoch)
    writer.add_scalar('Learning_rate', optimizer.param_groups[0]['lr'], epoch)
    
    # Histogrammes des poids
    for name, param in model.named_parameters():
        writer.add_histogram(f'weights/{name}', param, epoch)
        if param.grad is not None:
            writer.add_histogram(f'grads/{name}', param.grad, epoch)

writer.close()

# Visualiser: tensorboard --logdir=runs
```

### 5. Reproducibilité

```python
import random
import numpy as np
import torch

def seed_everything(seed=42):
    """Set all seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(42)

# Maintenant tous les résultats sont reproductibles
```

### 6. Profiling Performance

```python
import cProfile
import pstats
from io import StringIO

# Profile code
profiler = cProfile.Profile()
profiler.enable()

# Code à profiler
for _ in range(100):
    x = torch.randn(32, 100)
    y = model(x)
    loss = criterion(y, target)
    loss.backward()

profiler.disable()
stats = pstats.Stats(profiler, stream=StringIO())
stats.sort_stats('cumulative')
print(stats.getvalue())

# GPU profiling
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, 
                torch.profiler.ProfilerActivity.CUDA],
    on_trace_ready=torch.profiler.tensorboard_trace_handler('results')
) as prof:
    for x, y in train_loader:
        model(x)
        if prof.step() % 100 == 0:
            break

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

### 7. Validation Set Correctness

```python
# Simple sanity check
model.eval()
with torch.no_grad():
    # 1. Overfit on small batch
    small_batch = next(iter(train_loader))
    X, y = small_batch
    
    for _ in range(100):
        pred = model(X)
        loss = criterion(pred, y)
        print(f"Loss on same batch: {loss.item()}")
    
    # Loss devrait diminuer drastiquement (overfit)
    # Si pas, il y a un bug

# 2. Check data loading
for batch in train_loader:
    X, y = batch
    print(f"X shape: {X.shape}, dtype: {X.dtype}, device: {X.device}")
    print(f"X min: {X.min()}, max: {X.max()}")
    print(f"y shape: {y.shape}, dtype: {y.dtype}")
    break

# 3. Vérifier pas d'overfitting extrême
# Train loss devrait être proche de validation loss
```

## Pièges avancés

### 1. Dropout en eval mode

```python
# MAUVAIS
model.eval()
for _ in range(10):
    pred = model(x)  # Résultats varient (dropout toujours actif!)

# BON
model.eval()
torch.no_grad()
pred = model(x)  # Résultats déterministes
```

### 2. BatchNorm statistics

```python
# MAUVAIS - BatchNorm a des running_mean/running_var
model.eval()
for x in loader:
    y = model(x)  # Utilise batch stats, pas running stats !

# BON - Avec no_grad()
model.eval()
with torch.no_grad():
    for x in loader:
        y = model(x)  # Utilise running stats correctement
```

### 3. FP16 underflow

```python
# MAUVAIS - Petites valeurs deviennent 0 en float16
x = torch.randn(10) * 1e-5
x = x.half()  # float16
print(x)  # Beaucoup de zéros

# BON - Garder intermediate en float32
with autocast():
    # Compute en float16
    y = model(x)

# Loss en float32
loss = criterion(y.float(), target)
```
