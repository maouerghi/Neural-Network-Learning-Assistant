# TensorFlow RAG Dataset - 06: CNN et Computer Vision

## Couches Convolutionnelles

### Conv2D: La couche fondamentale

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Conv2D(filters, kernel_size, strides, padding, activation)
conv = layers.Conv2D(
    filters=64,              # Nombre de filtres
    kernel_size=3,           # 3x3 kernel
    strides=1,               # Pas de stride
    padding='same',          # "same" padding
    activation='relu'        # Activation
)

# Input: (batch, height, width, channels)
x = tf.random.normal((4, 32, 32, 3))  # RGB images
y = conv(x)
# Output: (batch, 32, 32, 64)

# Avec stride=2 et padding='valid'
conv2 = layers.Conv2D(64, kernel_size=3, strides=2, padding='valid')
y2 = conv2(x)
# Output: (batch, 15, 15, 64)  # Réduction spatial

# Dilated convolution (champs réceptifs larges)
conv_dilated = layers.Conv2D(64, kernel_size=3, padding='same', 
                             dilation_rate=2)
```

### Calcul des dimensions

```
H_out = (H_in + 2*padding - dilation*(kernel_size-1) - 1) / strides + 1
W_out = (W_in + 2*padding - dilation*(kernel_size-1) - 1) / strides + 1

Exemple: H_in=32, kernel=3, padding=1, strides=1
H_out = (32 + 2 - 1 - 1) / 1 + 1 = 32 (same)

Exemple: H_in=32, kernel=3, padding=0, strides=2
H_out = (32 + 0 - 1 - 1) / 2 + 1 = 15 (down)
```

### Pooling

```python
# Max pooling
maxpool = layers.MaxPooling2D(pool_size=2, strides=2)
# (batch, 32, 32, 64) → (batch, 16, 16, 64)

# Average pooling
avgpool = layers.AveragePooling2D(pool_size=2, strides=2)

# Global average pooling (avant classification)
global_avg = layers.GlobalAveragePooling2D()
# (batch, 32, 32, 64) → (batch, 64)

# Global max pooling
global_max = layers.GlobalMaxPooling2D()
```

## Architecture CNN simple: LeNet

```python
class LeNet(keras.Model):
    def __init__(self, num_classes=10):
        super().__init__()
        
        # Feature extraction
        self.conv1 = layers.Conv2D(6, kernel_size=5, activation='relu')
        # (1, 28, 28) → (6, 24, 24)
        
        self.pool1 = layers.MaxPooling2D(pool_size=2)
        # (6, 24, 24) → (6, 12, 12)
        
        self.conv2 = layers.Conv2D(16, kernel_size=5, activation='relu')
        # (6, 12, 12) → (16, 8, 8)
        
        self.pool2 = layers.MaxPooling2D(pool_size=2)
        # (16, 8, 8) → (16, 4, 4)
        
        # Classification
        self.flatten = layers.Flatten()
        self.dense1 = layers.Dense(120, activation='relu')
        self.dense2 = layers.Dense(84, activation='relu')
        self.dense3 = layers.Dense(num_classes)
    
    def call(self, x, training=None):
        # Feature extraction
        x = self.conv1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.pool2(x)
        
        # Classification
        x = self.flatten(x)
        x = self.dense1(x)
        x = self.dense2(x)
        x = self.dense3(x)
        
        return x

# Utilisation
model = LeNet(num_classes=10)
x = tf.random.normal((4, 28, 28, 1))
y = model(x)
print(y.shape)  # (4, 10)
```

## Modern Architecture: ResNet Block

```python
class ConvBlock(keras.layers.Layer):
    """Conv → BatchNorm → ReLU"""
    def __init__(self, filters, kernel_size=3, strides=1):
        super().__init__()
        self.conv = layers.Conv2D(filters, kernel_size, strides=strides,
                                 padding='same', use_bias=False)
        self.bn = layers.BatchNormalization()
        self.relu = layers.ReLU()
    
    def call(self, x, training=None):
        x = self.conv(x)
        x = self.bn(x, training=training)
        x = self.relu(x)
        return x

class ResidualBlock(keras.layers.Layer):
    """Bloc résiduel"""
    def __init__(self, filters, strides=1):
        super().__init__()
        self.conv1 = ConvBlock(filters, strides=strides)
        self.conv2 = keras.Sequential([
            layers.Conv2D(filters, 3, padding='same', use_bias=False),
            layers.BatchNormalization()
        ])
        
        # Skip connection
        if strides != 1:
            self.skip = keras.Sequential([
                layers.Conv2D(filters, 1, strides=strides),
                layers.BatchNormalization()
            ])
        else:
            self.skip = layers.Identity()
        
        self.relu = layers.ReLU()
    
    def call(self, x, training=None):
        identity = self.skip(x, training=training)
        
        out = self.conv1(x, training=training)
        out = self.conv2(out, training=training)
        
        out = out + identity
        out = self.relu(out)
        return out

# Test
block = ResidualBlock(filters=64)
x = tf.random.normal((4, 32, 32, 64))
y = block(x, training=True)
print(y.shape)  # (4, 32, 32, 64)
```

## Transfer Learning avec Modèles Pré-entraînés

```python
import tensorflow_hub as hub

# Option 1: Utiliser des modèles Keras pré-entraînés
model_resnet = keras.applications.ResNet50(
    weights='imagenet',         # Pré-entraîné sur ImageNet
    include_top=False,          # Sans dernière couche de classification
    input_shape=(224, 224, 3)
)

# Option 2: Fine-tuning (adapter toutes les couches)
# Geler certaines couches
for layer in model_resnet.layers[:100]:
    layer.trainable = False

# Ajouter custom head
inputs = keras.Input(shape=(224, 224, 3))
x = keras.applications.resnet50.preprocess_input(inputs)
x = model_resnet(x, training=True)  # Fine-tuning mode
x = layers.GlobalAveragePooling2D()(x)
outputs = layers.Dense(10, activation='softmax')(x)

model = keras.Model(inputs=inputs, outputs=outputs)

# Learning rates différents
optimizer = keras.optimizers.SGD([
    {'params': model_resnet.parameters(), 'lr': 1e-5},  # Backbone
    {'params': outputs.kernel, 'lr': 0.01}              # Head
])

# Compiler avec learning rates différents (plus complexe en TF)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')

# Option 3: Feature extraction (geler backbone)
for layer in model_resnet.layers:
    layer.trainable = False  # Geler tous les poids

# Ajouter simple head
model = keras.Sequential([
    keras.Input(shape=(224, 224, 3)),
    keras.applications.resnet50.preprocess_input,
    model_resnet,
    layers.GlobalAveragePooling2D(),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer=keras.optimizers.SGD(lr=0.01),
              loss='sparse_categorical_crossentropy')
```

## Data Augmentation pour Vision

```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Option 1: ImageDataGenerator (legacy)
train_datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.2,
    fill_mode='nearest'
)

# Option 2: Keras Layers (recommandé)
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.2),
    layers.RandomTranslation(0.1, 0.1),
    layers.RandomContrast(0.2),
])

# Utilisation
augmented_images = data_augmentation(images, training=True)

# Ou dans modèle
class AugmentedModel(keras.Model):
    def __init__(self):
        super().__init__()
        self.augment = data_augmentation
        self.backbone = keras.applications.ResNet50(weights='imagenet')
        self.head = keras.Sequential([
            layers.GlobalAveragePooling2D(),
            layers.Dense(10, activation='softmax')
        ])
    
    def call(self, x, training=None):
        if training:
            x = self.augment(x)
        
        x = keras.applications.resnet50.preprocess_input(x)
        x = self.backbone(x)
        x = self.head(x)
        return x
```

## Normalisation Images

```python
# ImageNet statistics
imagenet_mean = tf.constant([0.485, 0.456, 0.406])
imagenet_std = tf.constant([0.229, 0.224, 0.225])

def normalize_imagenet(images):
    """Normaliser avec ImageNet stats"""
    return (images - imagenet_mean) / imagenet_std

# Custom normalization
def normalize_custom(images, mean, std):
    return (images - mean) / (std + 1e-8)

# Dans dataset pipeline
def preprocess(image, label):
    image = tf.image.resize(image, [224, 224])
    image = image / 255.0  # [0, 1]
    image = normalize_imagenet(image)
    return image, label

train_dataset = train_dataset.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
```

## Evaluation Vision: Metrics

```python
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import numpy as np

def evaluate_classification(model, dataset):
    """Évaluer modèle sur dataset"""
    all_preds = []
    all_labels = []
    
    for X_batch, y_batch in dataset:
        y_pred = model(X_batch, training=False)
        predicted = tf.argmax(y_pred, axis=1).numpy()
        
        all_preds.extend(predicted)
        all_labels.extend(y_batch.numpy())
    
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
metrics = evaluate_classification(model, val_dataset)
print(f"Accuracy: {metrics['accuracy']:.4f}")
print(f"F1 Score: {metrics['f1']:.4f}")
```

## Multi-GPU avec Strategy

```python
# Détecte automatiquement GPUs
strategy = tf.distribute.MirroredStrategy()

print(f"Number of GPUs: {strategy.num_replicas_in_sync}")

# Build model dans strategy.scope()
with strategy.scope():
    model = keras.Sequential([
        keras.layers.Dense(64, activation='relu', input_shape=(10,)),
        keras.layers.Dense(2)
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(),
        loss='mse'
    )

# Fit comme d'habitude
model.fit(train_dataset, epochs=10)
```

## Visualisation de Feature Maps

```python
import matplotlib.pyplot as plt

def visualize_feature_maps(model, image, layer_name):
    """Extraire et visualiser les feature maps"""
    # Créer modèle jusqu'à layer
    layer_idx = next(i for i, l in enumerate(model.layers) 
                     if l.name == layer_name)
    intermediate_model = keras.Model(
        inputs=model.input,
        outputs=model.layers[layer_idx].output
    )
    
    # Forward pass
    features = intermediate_model(tf.expand_dims(image, 0))
    features = features[0].numpy()  # (H, W, C)
    
    # Visualiser
    num_features = min(64, features.shape[2])
    fig, axes = plt.subplots(8, 8, figsize=(12, 12))
    
    for i, ax in enumerate(axes.flat):
        if i < num_features:
            ax.imshow(features[:, :, i], cmap='gray')
        ax.axis('off')
    
    plt.show()

# Utilisation
image = tf.random.normal((224, 224, 3))
visualize_feature_maps(model, image, 'conv2d_0')
```

## Pièges courants

### 1. Oublier de normaliser les images

```python
# MAUVAIS - Images dans [0, 255]
x = images / 255.0  # Seulement [0, 1]
# Pas de normalisation par channel

# BON
x = tf.image.convert_image_dtype(images, tf.float32)
x = (x - imagenet_mean) / imagenet_std  # ImageNet normalized

# Ou avec preprocess_input
x = keras.applications.resnet50.preprocess_input(images)
```

### 2. Différente augmentation train/val

```python
# MAUVAIS
augment = keras.Sequential([
    layers.RandomCrop(224),
    layers.RandomFlip()
])

train_data = train_data.map(augment)
val_data = val_data.map(augment)  # Même augmentation !

# BON
train_augment = keras.Sequential([
    layers.RandomCrop(224, padding=32),
    layers.RandomFlip(),
])

val_resize = layers.Resizing(224, 224)

train_data = train_data.map(lambda x, y: (train_augment(x), y))
val_data = val_data.map(lambda x, y: (val_resize(x), y))
```

### 3. Input channels mismatch

```python
# MAUVAIS - Modèle attend 3 channels mais input 1
model = keras.applications.resnet50.load_model()  # Expect 3 channels
x = tf.random.normal((4, 224, 224, 1))  # 1 channel
y = model(x)  # Error!

# BON - Convertir channels
x = tf.repeat(x, 3, axis=3)  # (4, 224, 224, 1) → (4, 224, 224, 3)
y = model(x)
```

### 4. Pas de training flag en fine-tuning

```python
# MAUVAIS - BatchNorm utilise batch stats au lieu de running mean/std
model = keras.applications.resnet50.load_model(weights='imagenet')
y = model(x, training=False)  # ✗ Erreur pour fine-tuning

# BON
y = model(x, training=True)   # ✓ Correct pour fine-tuning
```

### 5. Data format incompatibilité

```python
# MAUVAIS - Mélanger 'channels_last' et 'channels_first'
keras.backend.set_image_data_format('channels_first')
x = tf.random.normal((4, 3, 224, 224))

model = keras.applications.resnet50.load_model()  # Expects channels_last
y = model(x)  # Error ou résultats faux

# BON - Cohérent
keras.backend.set_image_data_format('channels_last')
x = tf.random.normal((4, 224, 224, 3))
```