# Scikit-learn : Classification et Métriques d'Évaluation

## 1. Classification avec Scikit-learn

### Modèles de classification disponibles

#### Logistic Regression
```python
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
```

#### Support Vector Machine (SVM)
```python
from sklearn.svm import SVC

clf = SVC(kernel='rbf', C=1.0, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
```

#### Random Forest
```python
from sklearn.ensemble import RandomForestClassifier

clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
```

#### Gradient Boosting
```python
from sklearn.ensemble import GradientBoostingClassifier

clf = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
```

### Préparation des données avec Pipelines

Les pipelines permettent de chaîner le prétraitement et la classification :

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
```

### Division train/test

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42,
    stratify=y  # Important pour classes déséquilibrées
)
```

### Validation croisée

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(
    clf, X_train, y_train, 
    cv=5,  # 5-fold cross-validation
    scoring='accuracy'
)
print(f"Accuracy: {scores.mean():.3f} (+/- {scores.std():.3f})")
```

## 2. Métriques d'Évaluation

### Accuracy (Précision globale)

Proportion de prédictions correctes parmi toutes les prédictions.

```python
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.3f}")
```

**Utilisation** : Métrique générale, mais peut être trompeuse avec des classes déséquilibrées.

### Precision et Recall

**Precision** : Parmi les cas prédits positifs, combien sont réellement positifs ?
**Recall** : Parmi les cas positifs réels, combien ont été correctement détectés ?

```python
from sklearn.metrics import precision_score, recall_score

precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')

print(f"Precision: {precision:.3f}")
print(f"Recall: {recall:.3f}")
```

**Paramètre `average`** :
- `'binary'` : classification binaire
- `'micro'` : moyenne globale (tous les cas)
- `'macro'` : moyenne non pondérée par classe
- `'weighted'` : moyenne pondérée par classe (recommandée)

### F1-Score

Moyenne harmonique entre precision et recall. Balance entre les deux.

```python
from sklearn.metrics import f1_score

f1 = f1_score(y_test, y_pred, average='weighted')
print(f"F1-Score: {f1:.3f}")
```

**Interprétation** :
- F1 = 1 : Performance parfaite
- F1 = 0 : Performance nulle
- Recommandé quand precision ET recall sont importants

### Confusion Matrix

Montre les erreurs de classification détaillées.

```python
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()
```

### Classification Report

Résumé complet de toutes les métriques.

```python
from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred, target_names=['Banana', 'Sushi']))
```

**Résultat typique** :
```
              precision    recall  f1-score   support

      Banana       0.92      0.89      0.90       100
       Sushi       0.88      0.91      0.90       100

    accuracy                           0.90       200
   macro avg       0.90      0.90      0.90       200
weighted avg       0.90      0.90      0.90       200
```

### ROC-AUC (Classification binaire)

Évalue la capacité du modèle à discriminer les classes.

```python
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# Pour classification binaire
auc = roc_auc_score(y_test, y_pred_proba[:, 1])

fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba[:, 1])

plt.plot(fpr, tpr, label=f'ROC (AUC = {auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.show()
```

## 3. Exemple complet : Classification avec Évaluation

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Charger les données
X, y = load_iris(return_X_y=True)

# Division train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Prétraitement
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Entraînement
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train_scaled, y_train)

# Prédictions
y_pred = clf.predict(X_test_scaled)

# Évaluation
print("=== RÉSULTATS ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print(f"F1-Score: {f1_score(y_test, y_pred, average='weighted'):.3f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Matrice de confusion
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.show()
```

## 4. Bonnes pratiques

1. **Toujours utiliser stratified split** avec `stratify=y` pour classes déséquilibrées
2. **Standardiser les données** avant classification (StandardScaler, MinMaxScaler)
3. **Valider avec cross-validation** plutôt que train/test unique
4. **Comparer avec une baseline** : utiliser DummyClassifier pour référence
5. **Choisir les bonnes métriques** : accuracy pour données équilibrées, F1 pour données déséquilibrées
6. **Éviter l'overfitting** : surveiller les scores train vs test

## 5. Baseline de référence

```python
from sklearn.dummy import DummyClassifier

# Baseline : prédiction aléatoire
baseline = DummyClassifier(strategy='stratified', random_state=42)
baseline.fit(X_train, y_train)
baseline_pred = baseline.predict(X_test)

baseline_accuracy = accuracy_score(y_test, baseline_pred)
baseline_f1 = f1_score(y_test, baseline_pred, average='weighted')

print(f"Baseline Accuracy: {baseline_accuracy:.3f}")
print(f"Baseline F1-Score: {baseline_f1:.3f}")

# Votre modèle doit battre cette baseline
model_accuracy = accuracy_score(y_test, y_pred)
print(f"Amélioration: {(model_accuracy - baseline_accuracy):.3f}")
```