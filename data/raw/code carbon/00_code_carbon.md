# CodeCarbon : Mesurer l'Impact Énergétique

## 1. Installation et Configuration

### Installation
```bash
pip install codecarbon
```

### Import basique
```python
from codecarbon import EmissionsTracker
```

## 2. Tracker Simple : Mesurer une tâche spécifique

### Utilisation basique avec context manager
```python
from codecarbon import EmissionsTracker

# Mesurer une tâche spécifique
with EmissionsTracker() as tracker:
    # Votre code ici (entraînement, inférence, etc.)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

emissions = tracker.stop()
print(f"Émissions CO2 : {emissions:.6f} kg")
```

### Utilisation manuelle
```python
from codecarbon import EmissionsTracker

tracker = EmissionsTracker()
tracker.start()

# Votre code ici
for epoch in range(10):
    model.fit(X_batch, y_batch)

emissions = tracker.stop()
print(f"Émissions CO2 : {emissions:.6f} kg")
```

## 3. Tracker avancé : Configuration détaillée

### Paramètres importants
```python
from codecarbon import EmissionsTracker

tracker = EmissionsTracker(
    country_iso_code="FR",          # Code pays (FR pour France)
    region="Auvergne-Rhône-Alpes",  # Région (optionnel)
    log_level="INFO",                # Niveau de log
    measure_power_secs=5,            # Mesurer la puissance tous les 5 secondes
    tracking_mode="machine",         # Mode : machine ou online
    save_file_path="emissions.csv"   # Sauvegarder les résultats
)

tracker.start()
# Votre code
tracker.stop()
```

### Modes de suivi
- **`tracking_mode="machine"`** : Utilise la consommation locale (recommandé)
- **`tracking_mode="online"`** : Envoie les données à CodeCarbon Cloud

## 4. Tracker pour Deep Learning avec TensorFlow

### Intégration avec callback TensorFlow
```python
from codecarbon import EmissionsTracker
import tensorflow as tf

# Créer un callback personnalisé
class CarbonCallback(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.tracker = EmissionsTracker(country_iso_code="FR")
    
    def on_train_begin(self, logs=None):
        self.tracker.start()
    
    def on_train_end(self, logs=None):
        self.emissions = self.tracker.stop()
        print(f"Émissions totales : {self.emissions:.6f} kg CO2")

# Utilisation
tracker = CarbonCallback()
model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    callbacks=[tracker],
    verbose=1
)
```

### Alternative : Wrapper manuel
```python
from codecarbon import EmissionsTracker

tracker = EmissionsTracker(country_iso_code="FR")
tracker.start()

# Entraînement
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

training_emissions = tracker.stop()
print(f"Émissions d'entraînement : {training_emissions:.6f} kg CO2")

# Inférence
tracker.start()
predictions = model.predict(X_test, batch_size=32)
inference_emissions = tracker.stop()
print(f"Émissions d'inférence : {inference_emissions:.6f} kg CO2")
```

## 5. Tracker pour PyTorch

### Intégration simple
```python
from codecarbon import EmissionsTracker
import torch

tracker = EmissionsTracker(country_iso_code="FR")
tracker.start()

# Boucle d'entraînement PyTorch
for epoch in range(num_epochs):
    for batch_idx, (data, target) in enumerate(train_loader):
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

training_emissions = tracker.stop()
print(f"Émissions : {training_emissions:.6f} kg CO2")
```

## 6. Comparer plusieurs approches

### Exemple : CNN vs Transfer Learning
```python
from codecarbon import EmissionsTracker
from sklearn.metrics import accuracy_score, f1_score

results = {}

# Approche 1 : CNN personnalisé
print("=== CNN Personnalisé ===")
tracker = EmissionsTracker(country_iso_code="FR", save_file_path="cnn_emissions.csv")
tracker.start()

model_cnn = create_cnn_model()
model_cnn.fit(X_train, y_train, epochs=10, verbose=0)
y_pred_cnn = model_cnn.predict(X_test)

emissions_cnn = tracker.stop()
accuracy_cnn = accuracy_score(y_test, y_pred_cnn.argmax(axis=1))
f1_cnn = f1_score(y_test, y_pred_cnn.argmax(axis=1), average='weighted')

results['CNN'] = {
    'emissions': emissions_cnn,
    'accuracy': accuracy_cnn,
    'f1_score': f1_cnn
}

# Approche 2 : Transfer Learning
print("\n=== Transfer Learning (MobileNetV2) ===")
tracker = EmissionsTracker(country_iso_code="FR", save_file_path="transfer_learning_emissions.csv")
tracker.start()

base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False)
model_transfer = create_transfer_model(base_model)
model_transfer.fit(X_train, y_train, epochs=10, verbose=0)
y_pred_transfer = model_transfer.predict(X_test)

emissions_transfer = tracker.stop()
accuracy_transfer = accuracy_score(y_test, y_pred_transfer.argmax(axis=1))
f1_transfer = f1_score(y_test, y_pred_transfer.argmax(axis=1), average='weighted')

results['Transfer Learning'] = {
    'emissions': emissions_transfer,
    'accuracy': accuracy_transfer,
    'f1_score': f1_transfer
}

# Afficher les résultats
print("\n=== COMPARAISON ===")
for model_name, metrics in results.items():
    print(f"\n{model_name}:")
    print(f"  Émissions : {metrics['emissions']:.6f} kg CO2")
    print(f"  Accuracy : {metrics['accuracy']:.3f}")
    print(f"  F1-Score : {metrics['f1_score']:.3f}")
```

## 7. Visualiser les résultats

### Créer des graphiques comparatifs
```python
import matplotlib.pyplot as plt
import pandas as pd

# Préparer les données
data = {
    'Model': ['CNN', 'Transfer Learning', 'MLP'],
    'Emissions (kg CO2)': [0.0045, 0.0012, 0.0008],
    'Accuracy': [0.87, 0.92, 0.78],
    'F1-Score': [0.86, 0.91, 0.77]
}
df = pd.DataFrame(data)

# Graphique : Émissions vs Accuracy
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Émissions
ax1.bar(df['Model'], df['Emissions (kg CO2)'], color=['blue', 'green', 'red'])
ax1.set_ylabel('Émissions (kg CO2)', fontsize=12)
ax1.set_title('Impact Énergétique par Modèle', fontsize=14)
ax1.grid(axis='y', alpha=0.3)

# Accuracy
ax2.bar(df['Model'], df['Accuracy'], color=['blue', 'green', 'red'])
ax2.set_ylabel('Accuracy', fontsize=12)
ax2.set_title('Performance par Modèle', fontsize=14)
ax2.set_ylim([0.7, 1.0])
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('comparison.png', dpi=300)
plt.show()
```

### Tableau récapitulatif
```python
import pandas as pd

# Créer un DataFrame avec tous les résultats
results_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Emissions (kg CO2)': [results[m]['emissions'] for m in results],
    'Accuracy': [results[m]['accuracy'] for m in results],
    'F1-Score': [results[m]['f1_score'] for m in results],
    'Performance/Emissions': [
        results[m]['accuracy'] / results[m]['emissions'] 
        for m in results
    ]
})

print(results_df.to_string(index=False))
results_df.to_csv('results_summary.csv', index=False)
```

## 8. Exemple complet : Mesurer tout le pipeline

```python
from codecarbon import EmissionsTracker
import time

class PipelineAnalyzer:
    def __init__(self, country="FR"):
        self.country = country
        self.results = {}
    
    def track_phase(self, phase_name, func, *args, **kwargs):
        """Mesurer une phase du pipeline"""
        print(f"\n--- {phase_name} ---")
        tracker = EmissionsTracker(country_iso_code=self.country)
        
        start_time = time.time()
        tracker.start()
        
        result = func(*args, **kwargs)
        
        emissions = tracker.stop()
        elapsed_time = time.time() - start_time
        
        self.results[phase_name] = {
            'emissions': emissions,
            'time': elapsed_time,
            'result': result
        }
        
        print(f"Émissions : {emissions:.6f} kg CO2")
        print(f"Temps : {elapsed_time:.2f}s")
        
        return result
    
    def summary(self):
        """Afficher un résumé"""
        total_emissions = sum(r['emissions'] for r in self.results.values())
        print(f"\n=== RÉSUMÉ GLOBAL ===")
        print(f"Émissions totales : {total_emissions:.6f} kg CO2")
        for phase, data in self.results.items():
            print(f"{phase}: {data['emissions']:.6f} kg CO2 ({data['emissions']/total_emissions*100:.1f}%)")

# Utilisation
analyzer = PipelineAnalyzer(country="FR")

# Phase 1 : Prétraitement
X_train, X_test = analyzer.track_phase("Prétraitement des données", preprocess_data)

# Phase 2 : Entraînement
model = analyzer.track_phase("Entraînement du modèle", train_model, X_train, y_train)

# Phase 3 : Inférence
predictions = analyzer.track_phase("Inférence", model.predict, X_test)

# Phase 4 : Évaluation
metrics = analyzer.track_phase("Évaluation", evaluate_model, y_test, predictions)

# Afficher le résumé
analyzer.summary()
```

## 9. Conversion en équivalents compréhensibles

```python
def convert_emissions(kg_co2):
    """Convertir les émissions en équivalents compréhensibles"""
    conversions = {
        'km en voiture': kg_co2 / 0.2,              # ~200g CO2 par km
        'km en avion': kg_co2 / 0.285,              # ~285g CO2 par km
        'arbres à planter': kg_co2 / 20,            # 1 arbre = 20kg CO2/an
        'minutes de Netflix': kg_co2 / 0.000036,    # ~0.036g CO2 par minute
    }
    return conversions

emissions = 0.0045  # kg CO2
print(f"Émissions : {emissions:.6f} kg CO2")
print(f"Équivalent à :")
for activity, value in convert_emissions(emissions).items():
    print(f"  - {value:.0f} {activity}")
```

## 10. Bonnes pratiques

1. **Toujours mesurer une baseline** : DummyClassifier, modèle simple
2. **Comparer plusieurs configurations** : architectures, batch sizes, epochs
3. **Mesurer en phases distinctes** : entraînement, inférence, validation
4. **Sauvegarder les résultats** : CSV pour analyse ultérieure
5. **Analyser le compromis** : performance vs consommation énergétique
6. **Documenter le contexte** : pays, région, date, conditions de mesure
7. **Utiliser des modèles optimisés** : MobileNet, SqueezeNet pour moins d'énergie