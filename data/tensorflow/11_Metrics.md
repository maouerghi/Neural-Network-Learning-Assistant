# TensorFlow RAG Dataset - 11: Métriques et Evaluation

## Métriques Fondamentales

### Classification (Binary et Multiclass)

```python
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import numpy as np

# Données exemple
y_true = np.array([0, 1, 1, 0, 1, 0])
y_pred = np.array([0, 1, 0, 0, 1, 1])  # Classes prédites
y_pred_proba = np.array([0.1, 0.9, 0.4, 0.2, 0.8, 0.6])  # Probabilités

# Accuracy: % de prédictions correctes
accuracy = accuracy_score(y_true, y_pred)
# Ou avec TensorFlow
accuracy_tf = keras.metrics.Accuracy()
accuracy_tf.update_state(y_true, y_pred)
print(f"Accuracy: {accuracy_tf.result().numpy():.4f}")

# Precision: TP / (TP + FP)
# "De toutes les prédictions positives, combien sont vraiment positives?"
precision = precision_score(y_true, y_pred)

# Recall (Sensitivity): TP / (TP + FN)
# "De tous les positifs réels, combien on trouve?"
recall = recall_score(y_true, y_pred)

# F1 Score: harmonic mean de precision et recall
# Bon quand classes déséquilibrées
f1 = f1_score(y_true, y_pred)

# ROC-AUC: Area under ROC curve
# Utilise probabilités, pas classes
roc_auc = roc_auc_score(y_true, y_pred_proba)

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
```

### Confusion Matrix

```python
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

y_true = np.array([0, 1, 1, 0, 1, 0, 1, 1])
y_pred = np.array([0, 1, 0, 0, 1, 1, 1, 0])

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
print(cm)
# [[TN FP]
#  [FN TP]]

# Visualiser
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# Classification report détaillé
print(classification_report(y_true, y_pred))
```

### Regression Metrics

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

y_true = np.array([3.0, -0.5, 2.0, 7.0])
y_pred = np.array([2.5, 0.0, 2.0, 8.0])

# MSE (Mean Squared Error)
mse = mean_squared_error(y_true, y_pred)

# MAE (Mean Absolute Error)
mae = mean_absolute_error(y_true, y_pred)

# RMSE (Root Mean Squared Error)
rmse = np.sqrt(mse)

# R² Score (coefficient of determination)
# 1 = parfait, 0 = modèle moyen, <0 = pire que baseline
r2 = r2_score(y_true, y_pred)

print(f"MSE: {mse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R² Score: {r2:.4f}")
```

## Metrics dans Keras

### Built-in Metrics

```python
# Accuracy
model.compile(metrics=[keras.metrics.Accuracy()])
model.compile(metrics=['accuracy'])

# Precision et Recall
model.compile(metrics=[
    keras.metrics.Precision(),
    keras.metrics.Recall()
])

# AUC
model.compile(metrics=[keras.metrics.AUC()])

# Top-k accuracy (% de réponses correctes dans top-k)
model.compile(metrics=[keras.metrics.TopKCategoricalAccuracy(k=3)])

# Mean Squared Error / Mean Absolute Error
model.compile(metrics=[
    keras.metrics.MeanSquaredError(),
    keras.metrics.MeanAbsoluteError()
])

# Multiple metrics
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=[
        'accuracy',
        keras.metrics.Precision(),
        keras.metrics.Recall(),
        keras.metrics.AUC()
    ]
)
```

### Custom Metrics

```python
class F1Score(keras.metrics.Metric):
    """Custom F1 Score metric"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.precision = keras.metrics.Precision()
        self.recall = keras.metrics.Recall()
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        self.precision.update_state(y_true, y_pred, sample_weight)
        self.recall.update_state(y_true, y_pred, sample_weight)
    
    def result(self):
        p = self.precision.result()
        r = self.recall.result()
        return 2 * (p * r) / (p + r + 1e-8)
    
    def reset_states(self):
        self.precision.reset_states()
        self.recall.reset_states()

# Utilisation
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=[F1Score()]
)
```

## Evaluation Complète

### Après entraînement

```python
# Évaluer sur test set
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")

# Ou avec dataset
test_dataset = tf.data.Dataset.from_tensor_slices((X_test, y_test)).batch(32)
results = model.evaluate(test_dataset)
```

### Prédictions détaillées

```python
# Probabilités
y_pred_proba = model.predict(X_test)  # (N, num_classes)

# Classes
y_pred = np.argmax(y_pred_proba, axis=1)

# Calcul métrique
from sklearn.metrics import accuracy_score, f1_score

accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')

print(f"Accuracy: {accuracy:.4f}")
print(f"F1 Score: {f1:.4f}")
```

## Monitoring durant Entraînement

### Callbacks avec métriques

```python
# EarlyStopping basé sur métrique
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_accuracy',      # Monitorer accuracy
    patience=5,                   # Attendre 5 epochs
    restore_best_weights=True,
    mode='max'                    # Maximiser (pas minimiser)
)

# ReduceLROnPlateau
reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-7
)

# ModelCheckpoint avec métrique custom
checkpoint = keras.callbacks.ModelCheckpoint(
    'best_model.keras',
    monitor='val_f1_score',       # Métrique custom
    save_best_only=True,
    mode='max'
)

model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=100,
    callbacks=[early_stopping, reduce_lr, checkpoint]
)
```

### Custom Callback pour logging détaillé

```python
class MetricsCallback(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        # Prédire sur validation set
        y_pred = self.model.predict(X_val, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Calculer métriques
        from sklearn.metrics import f1_score, precision_score, recall_score
        
        f1 = f1_score(y_val, y_pred_classes, average='weighted')
        precision = precision_score(y_val, y_pred_classes, average='weighted')
        recall = recall_score(y_val, y_pred_classes, average='weighted')
        
        # Log
        print(f"\nEpoch {epoch+1} - F1: {f1:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}")

model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=100,
    callbacks=[MetricsCallback()]
)
```

## Multi-class vs Multilabel Classification

### Multi-class (une seule classe correcte)

```python
# 3 classes, 1 label par exemple
y_train = np.array([0, 1, 2, 1, 0])  # Classes mutuellement exclusives

model = keras.Sequential([
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(3, activation='softmax')  # Softmax
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',  # ou 'categorical_crossentropy' avec one-hot
    metrics=['accuracy']
)

# Ou si labels sont one-hot encoded
y_train_onehot = keras.utils.to_categorical(y_train, num_classes=3)
model.compile(
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
```

### Multilabel (plusieurs labels possibles)

```python
# 3 labels indépendants, chaque exemple peut avoir plusieurs labels
y_train = np.array([
    [1, 0, 1],  # Exemples 0 a labels 0 et 2
    [0, 1, 0],  # Exemple 1 a label 1
    [1, 1, 0],  # Exemple 2 a labels 0 et 1
])

model = keras.Sequential([
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(3, activation='sigmoid')  # Sigmoid (pas softmax)
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',  # Binary crossentropy pour chaque label
    metrics=[
        keras.metrics.BinaryAccuracy(),
        keras.metrics.Precision(),
        keras.metrics.Recall()
    ]
)
```

## Imbalanced Classes

Quand classes ne sont pas équilibrées:

```python
from sklearn.utils.class_weight import compute_class_weight

y_train = np.array([0, 0, 0, 0, 1, 1])  # 80% class 0, 20% class 1

# Calculer class weights
class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weight_dict = dict(enumerate(class_weights))
print(class_weight_dict)  # {0: 0.625, 1: 2.5}

# Utiliser dans training
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
model.fit(
    X_train, y_train,
    class_weight=class_weight_dict,  # Classes rares upsampled
    epochs=10
)

# Ou utiliser WeightedRandomSampler avec Dataset
def get_weighted_dataset(X, y, batch_size=32):
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y),
        y=y
    )
    
    weights = np.array([class_weights[int(label)] for label in y])
    
    dataset = tf.data.Dataset.from_tensor_slices((X, y, weights))
    dataset = dataset.shuffle(len(X))
    
    def sample_fn(x, y, w):
        return x, y
    
    dataset = dataset.sample_from_datasets(
        [dataset.filter(lambda x, y, w: y == i) 
         for i in np.unique(y)],
        weights=[np.sum(weights[y == i]) for i in np.unique(y)]
    )
    
    dataset = dataset.batch(batch_size)
    return dataset

weighted_dataset = get_weighted_dataset(X_train, y_train)
```

## Curves et Visualisations

### Learning Curves

```python
# Entraîner et sauvegarder history
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=100
)

# Visualiser
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# Loss
ax1.plot(history.history['loss'], label='Train Loss')
ax1.plot(history.history['val_loss'], label='Val Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.legend()
ax1.grid()

# Accuracy
ax2.plot(history.history['accuracy'], label='Train Accuracy')
ax2.plot(history.history['val_accuracy'], label='Val Accuracy')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.legend()
ax2.grid()

plt.tight_layout()
plt.show()

# Analyser courbes
train_loss = history.history['loss']
val_loss = history.history['val_loss']

# Overfitting check
if val_loss[-1] > train_loss[-1] * 1.5:
    print("Model is overfitting!")
```

### ROC-AUC Curve

```python
from sklearn.metrics import roc_curve, auc, roc_auc_score
import matplotlib.pyplot as plt

y_pred_proba = model.predict(X_test)[:, 1]  # Proba classe 1

# Calculer courbe ROC
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

# Visualiser
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC={roc_auc:.4f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.grid()
plt.show()
```

### Precision-Recall Curve

```python
from sklearn.metrics import precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt

y_pred_proba = model.predict(X_test)[:, 1]

# Calculer courbe P-R
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
avg_precision = average_precision_score(y_test, y_pred_proba)

# Visualiser
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, label=f'P-R Curve (AP={avg_precision:.4f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.legend()
plt.grid()
plt.show()
```

## Pièges courants

### 1. Utiliser accuracy avec classes déséquilibrées

```python
# MAUVAIS - Accuracy trompeuse
# Si 95% classe 0, 5% classe 1
# Prédire toujours 0 → 95% accuracy !

model.compile(metrics=['accuracy'])

# BON - Utiliser F1, Precision, Recall
model.compile(metrics=[
    keras.metrics.Precision(),
    keras.metrics.Recall(),
    keras.metrics.AUC()
])
```

### 2. Évaluer sur training set

```python
# MAUVAIS
train_loss, train_accuracy = model.evaluate(X_train, y_train)
print(f"Accuracy: {train_accuracy}")  # Trop optimiste

# BON - Évaluer sur test set séparé
test_loss, test_accuracy = model.evaluate(X_test, y_test)
```

### 3. Data leakage en preprocessing

```python
# MAUVAIS - Fit scaler sur tout le dataset
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train + X_test)  # Data leakage!
X_train_scaled = X_scaled[:len(X_train)]
X_test_scaled = X_scaled[len(X_train):]

# BON - Fit scaler seulement sur train
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Même fit
```

### 4. Confondre Precision et Recall

```python
# Precision = "combien de positifs prédits sont vrais?"
# Utilisé quand FP coûteux (ex: spam detection)

# Recall = "combien de positifs réels trouvons-nous?"
# Utilisé quand FN coûteux (ex: disease detection)

# Viser F1 si équilibre important
```