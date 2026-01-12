# PyTorch RAG Dataset - 05: Optimiseurs et Learning Rate Scheduling

## Optimiseurs fondamentaux

### SGD (Stochastic Gradient Descent)

```python
import torch.optim as optim

optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,      # Norme: 0.9
    weight_decay=0.0001,  # L2 regularization
    nesterov=True      # Nesterov momentum
)

# Usage dans training loop
for epoch in range(num_epochs):
    for X_batch, y_batch in train_loader:
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()  # Mise à jour SGD
```

### Adam (Adaptive Moment Estimation)

```python
# L'optimiseur le plus populaire en deep learning
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001,          # Défaut 0.001
    betas=(0.9, 0.999),  # (momentum, RMSprop)
    eps=1e-8,          # Stabilité numérique
    weight_decay=0.0001  # L2 reg
)

# Adam = meilleur learning rate par paramètre
# Plus facile à tuner que SGD
```

### AdamW (Adam Weight Decay)

```python
# Préféré à Adam pour deep learning moderne
optimizer = optim.AdamW(
    model.parameters(),
    lr=0.001,
    betas=(0.9, 0.999),
    weight_decay=0.01   # Décorrélé du gradient
)

# Différence: Adam mélange weight_decay et gradient descent
# AdamW découple pour meilleure régularisation
```

### Comparaison des optimiseurs

```python
# Pour vision (CNN)
optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

# Pour NLP/Transformers (Adam est meilleur)
optimizer = optim.AdamW(model.parameters(), lr=1e-4)

# Comparaison empirique:
# SGD + momentum: Lent à converger, meilleure généralisation finale
# Adam: Converge vite, généralisation parfois moins bonne
# AdamW: Meilleur des deux mondes (moderne)
```

## Learning Rate Scheduling

Le learning rate fixe n'est pas optimal. On veut le réduire quand on stagne.

### StepLR (réduire à intervalles fixes)

```python
scheduler = optim.lr_scheduler.StepLR(
    optimizer,
    step_size=10,      # Réduire LR tous les 10 epochs
    gamma=0.1          # LR *= 0.1
)

for epoch in range(100):
    for X_batch, y_batch in train_loader:
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    scheduler.step()  # Appel une fois par epoch
    
    print(f"Epoch {epoch}, LR={optimizer.param_groups[0]['lr']:.6f}")
    # Epoch 0, LR=0.001000
    # Epoch 10, LR=0.000100
    # Epoch 20, LR=0.000010
```

### ExponentialLR (décroissance exponentielle)

```python
scheduler = optim.lr_scheduler.ExponentialLR(
    optimizer,
    gamma=0.95  # LR *= 0.95 chaque epoch
)

# LR dépend exponentiellement du temps
# Smooth contrairement à StepLR
```

### CosineAnnealingLR (Cosine Annealing)

```python
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=100,      # Nombre d'epochs
    eta_min=0       # LR minimum
)

# LR suit une courbe cosinus
# Très populaire en vision
# LR = eta_min + 0.5 * (eta_max - eta_min) * (1 + cos(pi * t / T_max))
```

### ReduceLROnPlateau (réduire sur plateau)

```python
# Le meilleur pour production - basé sur validation metric
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',        # 'min' pour loss, 'max' pour accuracy
    factor=0.1,        # LR *= 0.1
    patience=5,        # Attendre 5 epochs sans amélioration
    min_lr=1e-6,       # LR minimum
    verbose=True
)

best_val_loss = float('inf')

for epoch in range(100):
    # Training
    train_loss = train_one_epoch(model, train_loader, optimizer)
    
    # Validation
    val_loss = evaluate(model, val_loader)
    
    # Ajuster LR basé sur val_loss
    scheduler.step(val_loss)
    
    print(f"Epoch {epoch}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
```

## Warmup (augmentation initiale du LR)

```python
# Initialement LR est trop grand
# Warmup: augmenter progressivement pendant quelques epochs

class LinearWarmupScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = optimizer.param_groups[0]['lr']
    
    def step(self, epoch):
        if epoch < self.warmup_epochs:
            # Augmenter linéairement
            lr = self.base_lr * (epoch / self.warmup_epochs)
        else:
            # Après warmup: cosine decay
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.base_lr * 0.5 * (1 + np.cos(np.pi * progress))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        return lr

# Utilisation
optimizer = optim.AdamW(model.parameters(), lr=0.001)
scheduler = LinearWarmupScheduler(optimizer, warmup_epochs=5, total_epochs=100)

for epoch in range(100):
    train(model, train_loader, optimizer)
    lr = scheduler.step(epoch)
    print(f"Epoch {epoch}, LR={lr:.6f}")
```

## LambdaLR (custom scheduling)

```python
# Définir une fonction pour calculer multiplicateur
def lr_lambda(epoch):
    if epoch < 10:
        return 1.0  # LR normal
    elif epoch < 50:
        return 0.5  # LR réduit de 50%
    else:
        return 0.1  # LR réduit de 90%

scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

for epoch in range(100):
    train(model, train_loader, optimizer)
    scheduler.step()
```

## Accumulation de gradients (pseudo large batch)

Quand batch_size limité par GPU memory mais on veut grands batches:

```python
accumulation_steps = 4
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(num_epochs):
    for batch_idx, (X_batch, y_batch) in enumerate(train_loader):
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch) / accumulation_steps
        
        loss.backward()  # Gradients s'accumulent !
        
        if (batch_idx + 1) % accumulation_steps == 0:
            optimizer.step()      # Mise à jour après 4 batches
            optimizer.zero_grad()

# Effet: Équivalent à batch_size * accumulation_steps
# Mais avec memory de batch_size seul
```

## Gradient Clipping (stabilité d'entraînement)

```python
import torch.nn as nn

optimizer = optim.Adam(model.parameters())

for epoch in range(num_epochs):
    for X_batch, y_batch in train_loader:
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        
        optimizer.zero_grad()
        loss.backward()
        
        # Clipper gradients si trop grands (exploding gradients)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
```

Utile pour RNN/Transformers où gradients peuvent exploser.

## Early Stopping

```python
class EarlyStopping:
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
    
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop

early_stopping = EarlyStopping(patience=5)

for epoch in range(100):
    train_loss = train_one_epoch(model, train_loader, optimizer)
    val_loss = evaluate(model, val_loader)
    
    if early_stopping(val_loss):
        print(f"Arrêt à epoch {epoch}")
        break
    
    print(f"Epoch {epoch}, Val Loss: {val_loss:.4f}")
```

## Pattern complet: Training avec tous les éléments

```python
import torch
import torch.nn as nn
import torch.optim as optim

model = SimpleNet(10, 64, 2)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
early_stopping = EarlyStopping(patience=5)

for epoch in range(100):
    # Training phase
    model.train()
    train_loss = 0
    for X_batch, y_batch in train_loader:
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        train_loss += loss.item()
    
    train_loss /= len(train_loader)
    
    # Validation phase
    model.eval()
    val_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            val_loss += loss.item()
            
            _, predicted = torch.max(y_pred, 1)
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)
    
    val_loss /= len(val_loader)
    val_acc = correct / total
    
    # Scheduling
    scheduler.step()
    
    # Early stopping
    if early_stopping(val_loss):
        print(f"Early stop at epoch {epoch}")
        break
    
    print(f"Epoch {epoch}: Train Loss {train_loss:.4f}, Val Loss {val_loss:.4f}, Acc {val_acc:.4f}")
```

## Pièges courants

### 1. scheduler.step() au mauvais endroit

```python
# MAUVAIS - step après backward mais avant optimizer.step()
loss.backward()
scheduler.step()      # Trop tôt !
optimizer.step()

# BON - step après optimizer.step()
loss.backward()
optimizer.step()
scheduler.step()      # Correct
```

### 2. Oublier zero_grad()

```python
# MAUVAIS - Gradients accumulent
for data in loader:
    loss = criterion(model(data), target)
    loss.backward()
    optimizer.step()

# BON
for data in loader:
    optimizer.zero_grad()
    loss = criterion(model(data), target)
    loss.backward()
    optimizer.step()
```

### 3. Learning rate trop élevé

```python
# Si loss devient NaN → LR trop haut
# Réduire de 10x si doute
optimizer = optim.Adam(model.parameters(), lr=0.0001)  # Pas 0.01
```
