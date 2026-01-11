# PyTorch RAG Dataset - 10: Metrics et Evaluation

## Concept Fondamental: Pourquoi les Metrics?

La loss ne dit pas tout. Une model peut avoir une loss basse mais classifier mal certaines classes.

```python
# MAUVAIS - Optimiser seulement la loss
train_loss = 0.001
val_loss = 0.05
# Mais comment savons-nous si le modèle est bon?

# BON - Suivre loss + metrics
train_loss = 0.001
train_accuracy = 0.98
val_loss = 0.05
val_accuracy = 0.92
# Beaucoup plus informatif!
```

### Catégories de Metrics

1. **Classification** - Accuracy, Precision, Recall, F1, AUC
2. **Regression** - MAE, RMSE, R²
3. **NLP** - BLEU, ROUGE, METEOR, Perplexity
4. **Vision** - mAP, IoU (detection/segmentation)
5. **Ranking** - NDCG, MRR, MAP
6. **Generation** - BLEU, CIDEr, SPICE (image captioning)

---

## Classification Metrics (Binary et Multiclass)

### Confusion Matrix et dérivés

```python
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import torch

# Predictions et labels
y_true = torch.tensor([0, 1, 1, 0, 1, 1, 0, 0])
y_pred = torch.tensor([0, 1, 0, 0, 1, 1, 0, 1])

# Confusion Matrix
cm = confusion_matrix(y_true.numpy(), y_pred.numpy())
# [[4, 1],   # True Negatives=4, False Positives=1
#  [1, 2]]   # False Negatives=1, True Positives=2

# Extraire valeurs
tn, fp, fn, tp = cm.ravel()

print(f"TP={tp}, FP={fp}, TN={tn}, FN={fn}")
```

### Accuracy

```python
# Accuracy = (TP + TN) / (TP + FP + FN + TN)
# Pourcentage de prédictions correctes

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_true, y_pred)
# accuracy = 6 / 8 = 0.75

# Ou manuel
accuracy_manual = (y_true == y_pred).float().mean()

# Problème: Mauvais avec classes déséquilibrées
# Si 95% données classe 0, modèle qui prédit toujours 0 a 95% accuracy!
```

### Precision et Recall

```python
from sklearn.metrics import precision_score, recall_score

# Precision = TP / (TP + FP) - "Quelle proportion des prédictions positives sont correctes?"
precision = precision_score(y_true, y_pred)
# precision = 2 / (2 + 1) = 0.67

# Recall = TP / (TP + FN) - "Quelle proportion des positifs réels sont détectés?"
recall = recall_score(y_true, y_pred)
# recall = 2 / (2 + 1) = 0.67

# Trade-off: Plus tu dois haute precision, plus bas recall (et vice-versa)
```

### F1-Score (Harmonic Mean)

```python
from sklearn.metrics import f1_score

# F1 = 2 * (precision * recall) / (precision + recall)
# Balance precision et recall

f1 = f1_score(y_true, y_pred)
# f1 = 2 * (0.67 * 0.67) / (0.67 + 0.67) = 0.67

# Meilleur pour données déséquilibrées
# Surtout si False Negatives/Positives sont coûteux
```

### ROC-AUC (Receiver Operating Characteristic)

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

# AUC = Area Under the Curve
# Mesure la probabilité que le modèle classe un positif > un négatif

y_prob = torch.tensor([0.1, 0.9, 0.4, 0.2, 0.8, 0.95, 0.15, 0.85])

auc = roc_auc_score(y_true.numpy(), y_prob.numpy())
# auc = 0.92 (parfait = 1.0)

# Plot ROC curve
fpr, tpr, thresholds = roc_curve(y_true.numpy(), y_prob.numpy())

plt.plot(fpr, tpr, label=f'AUC = {auc:.3f}')
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.show()
```

### Precision-Recall Curve

```python
from sklearn.metrics import precision_recall_curve, average_precision_score

# Utile quand positives sont rares (déséquilibrés)
precision_vals, recall_vals, _ = precision_recall_curve(
    y_true.numpy(), 
    y_prob.numpy()
)

ap = average_precision_score(y_true.numpy(), y_prob.numpy())

plt.plot(recall_vals, precision_vals, label=f'AP = {ap:.3f}')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.legend()
plt.show()
```

### Multiclass Metrics

```python
from sklearn.metrics import f1_score, precision_score, recall_score

# 3 classes: 0, 1, 2
y_true_mc = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
y_pred_mc = torch.tensor([0, 1, 1, 0, 1, 2, 0, 2])

# Différentes moyennes
f1_weighted = f1_score(y_true_mc, y_pred_mc, average='weighted')  # Poids par classe
f1_macro = f1_score(y_true_mc, y_pred_mc, average='macro')        # Moyenne simple
f1_micro = f1_score(y_true_mc, y_pred_mc, average='micro')        # Globale

print(f"F1 Weighted: {f1_weighted:.3f}")
print(f"F1 Macro: {f1_macro:.3f}")
print(f"F1 Micro: {f1_micro:.3f}")

# Rapport détaillé par classe
report = classification_report(y_true_mc, y_pred_mc)
print(report)
```

---

## Regression Metrics

### MAE (Mean Absolute Error)

```python
from sklearn.metrics import mean_absolute_error

y_true_reg = torch.tensor([1.0, 2.0, 3.0, 4.0])
y_pred_reg = torch.tensor([1.1, 1.9, 3.2, 3.8])

mae = mean_absolute_error(y_true_reg, y_pred_reg)
# mae = (|0.1| + |0.1| + |0.2| + |0.2|) / 4 = 0.15

# Avantage: Même unités que target, robuste aux outliers
```

### RMSE (Root Mean Squared Error)

```python
from sklearn.metrics import mean_squared_error
import numpy as np

mse = mean_squared_error(y_true_reg, y_pred_reg)
rmse = np.sqrt(mse)
# rmse = sqrt((0.01 + 0.01 + 0.04 + 0.04) / 4) = 0.137

# Pénalise plus les grandes erreurs (outliers)
# Moins robuste aux outliers que MAE
```

### R² (Coefficient of Determination)

```python
from sklearn.metrics import r2_score

r2 = r2_score(y_true_reg, y_pred_reg)
# r2 = 1 - (SS_res / SS_tot)
# r2 = 1.0 parfait, 0.0 nul, <0 pire que baseline

# Interprétation: % de variance expliquée
# r2 = 0.95 → 95% de variance expliquée
```

### MAPE (Mean Absolute Percentage Error)

```python
def mape(y_true, y_pred):
    return torch.mean(torch.abs((y_true - y_pred) / y_true))

mape_val = mape(y_true_reg, y_pred_reg)
# Utile pour comparer erreurs à différentes échelles
```

---

## Pratique: Metrics dans Training Loop

### Simple Classification

```python
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

model = nn.Linear(10, 2)  # Binary classification
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters())

def evaluate_classification(model, dataloader):
    model.eval()
    
    all_preds = []
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            logits = model(X_batch)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            
            all_preds.extend(preds.numpy())
            all_probs.extend(probs[:, 1].numpy())  # Proba classe 1
            all_labels.extend(y_batch.numpy())
    
    # Calculer metrics
    metrics = {
        'accuracy': accuracy_score(all_labels, all_preds),
        'f1': f1_score(all_labels, all_preds),
        'auc': roc_auc_score(all_labels, all_probs)
    }
    
    return metrics

# Training
for epoch in range(10):
    for X_batch, y_batch in train_loader:
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    # Validation metrics
    val_metrics = evaluate_classification(model, val_loader)
    print(f"Epoch {epoch}: Accuracy={val_metrics['accuracy']:.3f}, F1={val_metrics['f1']:.3f}, AUC={val_metrics['auc']:.3f}")
```

### Regression

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def evaluate_regression(model, dataloader):
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            preds = model(X_batch)
            
            all_preds.extend(preds.squeeze().numpy())
            all_labels.extend(y_batch.numpy())
    
    metrics = {
        'mae': mean_absolute_error(all_labels, all_preds),
        'rmse': np.sqrt(mean_squared_error(all_labels, all_preds)),
        'r2': r2_score(all_labels, all_preds)
    }
    
    return metrics
```

---

## NLP Metrics

### Perplexity (Language Models)

```python
import torch
import torch.nn.functional as F

def compute_perplexity(model, dataloader):
    """Perplexity = exp(average_loss)"""
    model.eval()
    
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for input_ids, attention_mask, labels in dataloader:
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            
            total_loss += loss.item() * input_ids.shape[0]
            total_tokens += input_ids.shape[0]
    
    avg_loss = total_loss / total_tokens
    perplexity = torch.exp(torch.tensor(avg_loss))
    
    return perplexity.item()

# Lower perplexity = better language model
ppl = compute_perplexity(model, test_loader)
print(f"Perplexity: {ppl:.2f}")
```

### BLEU Score (Translation, Summarization)

```python
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu

# Référence: "the cat is on the mat"
# Prédiction: "the cat is on mat"

reference = [['the', 'cat', 'is', 'on', 'the', 'mat']]
hypothesis = ['the', 'cat', 'is', 'on', 'mat']

# BLEU-1, BLEU-2, BLEU-3, BLEU-4
bleu_score = sentence_bleu(reference, hypothesis, weights=(0.25, 0.25, 0.25, 0.25))
# bleu_score ≈ 0.71

# Corpus BLEU (moyenne sur tous les exemples)
references = [[['the', 'cat'], ['a', 'cat']]]
hypotheses = [['the', 'cat']]
corpus_bleu_score = corpus_bleu(references, hypotheses)

# Range: 0-1, Higher is better
# Mais parfois biaisé (récompense n-grams, pénalise courtes phrases)
```

### ROUGE Score (Summarization)

```python
from rouge_score import rouge_scorer

# ROUGE = Recall-Oriented Understudy for Gisting Evaluation
# Plus proche de human judgment que BLEU

reference = "the cat is on the mat"
hypothesis = "the cat is on mat"

scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
scores = scorer.score(reference, hypothesis)

print(f"ROUGE-1: {scores['rouge1'].fmeasure:.3f}")
print(f"ROUGE-2: {scores['rouge2'].fmeasure:.3f}")
print(f"ROUGE-L: {scores['rougeL'].fmeasure:.3f}")

# ROUGE-1: Unigram overlap
# ROUGE-2: Bigram overlap
# ROUGE-L: Longest common subsequence
```

### METEOR (Better correlation with human judgment)

```python
from nltk.translate.meteor_score import meteor_score

reference = ['the', 'cat', 'is', 'on', 'the', 'mat']
hypothesis = ['the', 'cat', 'is', 'on', 'mat']

meteor = meteor_score([reference], hypothesis)
# meteor ≈ 0.92

# Plus proche de human judgment que BLEU
# Considère synonymes, stemming, etc.
```

---

## Vision Metrics

### Intersection over Union (IoU) - Segmentation/Detection

```python
def compute_iou(pred_mask, gt_mask):
    """
    IoU = Intersection / Union
    """
    intersection = torch.logical_and(pred_mask, gt_mask).sum()
    union = torch.logical_or(pred_mask, gt_mask).sum()
    
    iou = intersection.float() / union.float()
    return iou.item()

# Example
pred = torch.tensor([[1, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=torch.bool)
gt = torch.tensor([[1, 1, 1], [0, 0, 0], [0, 0, 0]], dtype=torch.bool)

iou = compute_iou(pred, gt)
# iou = 2 / 4 = 0.5
```

### mAP (mean Average Precision) - Object Detection

```python
from torchvision.ops import box_iou

def compute_map(predictions, ground_truths, iou_threshold=0.5):
    """
    Simplified mAP calculation
    predictions: list of (boxes, scores, class_ids)
    ground_truths: list of (boxes, class_ids)
    """
    
    # Pour chaque classe
    aps = []
    
    for class_id in range(num_classes):
        # Filter par classe
        class_preds = [p for p in predictions if p['class_id'] == class_id]
        class_gts = [g for g in ground_truths if g['class_id'] == class_id]
        
        # Sort predictions par score
        class_preds.sort(key=lambda x: x['score'], reverse=True)
        
        # Calculer precision/recall
        tp = []
        fp = []
        
        for pred in class_preds:
            # Trouver meilleur matching GT
            best_iou = 0
            best_gt_idx = -1
            
            for i, gt in enumerate(class_gts):
                iou = box_iou(pred['box'], gt['box'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = i
            
            # TP si IoU > threshold et pas utilisé
            if best_iou > iou_threshold and best_gt_idx not in used_indices:
                tp.append(1)
                used_indices.add(best_gt_idx)
            else:
                fp.append(1)
        
        # Average Precision
        tp_cumsum = torch.cumsum(torch.tensor(tp), dim=0)
        fp_cumsum = torch.cumsum(torch.tensor(fp), dim=0)
        
        recalls = tp_cumsum / len(class_gts)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
        
        # AP = area under P-R curve
        ap = torch.trapz(precisions, recalls)
        aps.append(ap.item())
    
    return torch.mean(torch.tensor(aps)).item()  # mAP
```

---

## Custom Metrics avec PyTorch Lightning

```python
import pytorch_lightning as pl
from torchmetrics import Accuracy, F1Score, AUROC

class ClassificationModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = nn.Linear(10, 2)
        
        # Metrics
        self.train_acc = Accuracy(task='binary')
        self.val_acc = Accuracy(task='binary')
        self.val_f1 = F1Score(task='binary')
        self.val_auroc = AUROC(task='binary')
    
    def forward(self, x):
        return self.model(x)
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        
        # Log metrics
        preds = torch.argmax(logits, dim=1)
        self.train_acc(preds, y)
        self.log('train_loss', loss)
        self.log('train_acc', self.train_acc, on_step=True, on_epoch=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        
        preds = torch.argmax(logits, dim=1)
        probs = torch.softmax(logits, dim=1)
        
        self.val_acc(preds, y)
        self.val_f1(preds, y)
        self.val_auroc(probs[:, 1], y)
        
        self.log('val_loss', loss)
        self.log('val_acc', self.val_acc)
        self.log('val_f1', self.val_f1)
        self.log('val_auroc', self.val_auroc)
    
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=0.001)

# Training
trainer = pl.Trainer(max_epochs=10)
trainer.fit(model, train_loader, val_loader)
```

---

## Sélectionner les bonnes Metrics

### Decision Tree: Quel metric utiliser?

```
Binary Classification?
├─ Classes équilibrées?
│  ├─ Oui → Accuracy
│  └─ Non → F1, AUC
├─ Besoin de probabilités? → AUC
└─ Rare positives + coûteux? → Precision-Recall

Multiclass?
├─ Classes équilibrées → Accuracy, Macro F1
└─ Classes déséquilibrées → Weighted F1, per-class metrics

Regression?
├─ Valeurs similaires → MAE
├─ Outliers importants → RMSE
└─ Comparaison à baseline → R²

NLP?
├─ Language model → Perplexity
├─ Translation → BLEU, METEOR
├─ Summarization → ROUGE
└─ Classification texte → F1, AUC

Vision?
├─ Classification → Accuracy, F1, AUC
├─ Detection → mAP
└─ Segmentation → IoU, Dice
```

---

## Pièges courants avec Metrics

### 1. Optimization Metric ≠ Evaluation Metric

```python
# MAUVAIS - Optimiser sur accuracy alors que data déséquilibrée
optimizer_metric = 'accuracy'

# BON - Choisir approprié au problème
optimizer_metric = 'f1' if imbalanced else 'accuracy'

# En général, si possible:
# - Train sur loss (stable)
# - Évaluer sur multiple metrics (accuracy, f1, auc, etc.)
# - Early stopping sur validation metric (f1)
```

### 2. Train/Val/Test Leakage

```python
# MAUVAIS - Normaliser avant split
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # Fit on all data !
X_train, X_test = train_test_split(X_scaled)

# BON - Fit sur train, transform all
X_train, X_test = train_test_split(X)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Pas fit !

# Même pour metrics: ne pas inclure test data dans moyenne
```

### 3. Metric Averaging pour classes déséquilibrées

```python
# MAUVAIS - Macro average ignore l'importance des classes
f1_macro = f1_score(y_true, y_pred, average='macro')

# BON - Weighted average considère class size
f1_weighted = f1_score(y_true, y_pred, average='weighted')

# Ou rapporter per-class
report = classification_report(y_true, y_pred)
```

### 4. Oublier Statistical Significance

```python
# MAUVAIS - Comparer deux modèles sans interval de confiance
model_a_acc = 0.850
model_b_acc = 0.851
# "B est meilleur!"

# BON - Calculer confidence intervals
from scipy import stats

acc_a = [0.85, 0.848, 0.852]  # Résultats de K-fold
acc_b = [0.851, 0.849, 0.853]

ci_a = stats.t.interval(0.95, len(acc_a)-1, loc=np.mean(acc_a), scale=stats.sem(acc_a))
ci_b = stats.t.interval(0.95, len(acc_b)-1, loc=np.mean(acc_b), scale=stats.sem(acc_b))

# Si intervals overlap → pas de différence statistique
print(f"A: {ci_a}, B: {ci_b}")
```

### 5. BLEU/ROUGE blindness

```python
# MAUVAIS - Utiliser seulement BLEU pour évaluer traduction
bleu = corpus_bleu(references, hypotheses)

# BON - Combiner avec human eval ou d'autres metrics
human_score = human_evaluation()
meteor_score = compute_meteor(references, hypotheses)
overall = (bleu + meteor_score + human_score) / 3

# BLEU peut récompenser n-grams sans cohérence sémantique
```

---

## Monitoring avec TensorBoard

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('runs/experiment')

for epoch in range(num_epochs):
    # Training
    train_loss = train_one_epoch(...)
    train_metrics = evaluate_classification(model, train_loader)
    
    # Validation
    val_loss = evaluate_loss(model, val_loader)
    val_metrics = evaluate_classification(model, val_loader)
    
    # Log everything
    writer.add_scalar('Loss/train', train_loss, epoch)
    writer.add_scalar('Loss/val', val_loss, epoch)
    
    writer.add_scalar('Accuracy/train', train_metrics['accuracy'], epoch)
    writer.add_scalar('Accuracy/val', val_metrics['accuracy'], epoch)
    
    writer.add_scalar('F1/train', train_metrics['f1'], epoch)
    writer.add_scalar('F1/val', val_metrics['f1'], epoch)
    
    writer.add_scalar('AUC/train', train_metrics['auc'], epoch)
    writer.add_scalar('AUC/val', val_metrics['auc'], epoch)
    
    # Confusion matrix
    cm = confusion_matrix(val_labels, val_preds)
    writer.add_histogram('CM', cm, epoch)
    
    # Learning rate
    writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)

writer.close()
# Visualize: tensorboard --logdir=runs
```

---

## Résumé: Best Practices Metrics

```
✅ DO:
- Utiliser multiple metrics (loss + accuracy + f1)
- Choisir metric approprié au problème
- Rapporter confidence intervals
- Normaliser train/val/test séparément
- Loguer tous les metrics
- Early stopping sur validation metric
- Per-class metrics pour classes déséquilibrées

❌ DON'T:
- Optimiser seulement sur accuracy
- Mélanger train/val/test pour preprocessing
- Utiliser macro average pour data déséquilibrée
- Ignorer class imbalance
- Rapporter un seul metric
- Trust BLEU/ROUGE seul pour NLP
- Comparer sans statistical significance
```

---

## Quick Reference: Metric Dictionary

| Problème | Metric Principal | Secondaires |
|----------|------------------|-------------|
| **Binary Class.** | AUC, F1 | Accuracy, Precision, Recall |
| **Multiclass** | Weighted F1 | Per-class F1, Accuracy |
| **Imbalanced** | F1, AUC | Precision, Recall, Specificity |
| **Regression** | RMSE, MAE | R², MAPE |
| **Translation** | METEOR | BLEU, ROUGE |
| **Summarization** | ROUGE | BLEU, human eval |
| **Detection** | mAP | Per-class mAP, Recall |
| **Segmentation** | IoU, Dice | Accuracy, F1 |
| **Language Model** | Perplexity | Loss, Accuracy |