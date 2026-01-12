# Vision par Ordinateur : OpenCV et PIL/Pillow

## 1. Installation

### OpenCV
```bash
pip install opencv-python
# ou pour plus de fonctionnalités
pip install opencv-contrib-python
```

### PIL/Pillow
```bash
pip install Pillow
```

### Imports basiques
```python
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
```

## 2. Charger et afficher des images

### Avec OpenCV (BGR par défaut)
```python
import cv2
import matplotlib.pyplot as plt

# Charger une image
img = cv2.imread('image.jpg')

# OpenCV charge en BGR, convertir en RGB pour matplotlib
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Afficher
plt.imshow(img_rgb)
plt.title('Image')
plt.axis('off')
plt.show()

# Informations sur l'image
print(f"Shape: {img.shape}")  # (hauteur, largeur, canaux)
print(f"Type: {img.dtype}")
print(f"Min: {img.min()}, Max: {img.max()}")
```

### Avec PIL (format RGB natif)
```python
from PIL import Image
import matplotlib.pyplot as plt

# Charger une image
img = Image.open('image.jpg')

# Afficher
plt.imshow(img)
plt.title('Image')
plt.axis('off')
plt.show()

# Informations
print(f"Size: {img.size}")        # (largeur, hauteur)
print(f"Mode: {img.mode}")        # 'RGB', 'RGBA', etc.

# Convertir en numpy array
img_array = np.array(img)
print(f"Array shape: {img_array.shape}")
```

## 3. Redimensionner les images

### OpenCV
```python
import cv2

img = cv2.imread('image.jpg')

# Redimensionner en spécifiant les dimensions
img_resized = cv2.resize(img, (224, 224))

# Redimensionner en spécifiant un ratio
height, width = img.shape[:2]
new_width = width // 2
new_height = height // 2
img_resized = cv2.resize(img, (new_width, new_height))

# Différentes interpolations
img_resized = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)  # Par défaut
img_resized = cv2.resize(img, (224, 224), interpolation=cv2.INTER_CUBIC)   # Meilleure qualité
img_resized = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)    # Pour réduire
```

### PIL
```python
from PIL import Image

img = Image.open('image.jpg')

# Redimensionner
img_resized = img.resize((224, 224))

# Avec resampling
img_resized = img.resize((224, 224), Image.LANCZOS)
```

## 4. Normaliser les pixels

### Pour Deep Learning
```python
import numpy as np

# Normaliser entre 0 et 1
img_normalized = img.astype('float32') / 255.0

# Normaliser avec standardisation (ImageNet)
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])
img_normalized = (img_normalized - mean) / std
```

## 5. Augmentation de données avec OpenCV

### Rotation
```python
import cv2
import numpy as np

img = cv2.imread('image.jpg')
height, width = img.shape[:2]

# Créer la matrice de rotation
center = (width // 2, height // 2)
angle = 30  # degrés
scale = 1.0
rotation_matrix = cv2.getRotationMatrix2D(center, angle, scale)

# Appliquer la rotation
img_rotated = cv2.warpAffine(img, rotation_matrix, (width, height))
```

### Flip (retournement)
```python
# Retournement horizontal
img_flipped_h = cv2.flip(img, 1)

# Retournement vertical
img_flipped_v = cv2.flip(img, 0)

# Retournement diagonal
img_flipped_d = cv2.flip(img, -1)
```

### Décalage (translation)
```python
import cv2
import numpy as np

height, width = img.shape[:2]
shift_x, shift_y = 50, 30

# Matrice de translation
translation_matrix = np.float32([
    [1, 0, shift_x],
    [0, 1, shift_y]
])

img_shifted = cv2.warpAffine(img, translation_matrix, (width, height))
```

### Zoom
```python
import cv2

height, width = img.shape[:2]
zoom_factor = 1.2

# Redimensionner pour zoom in
new_height = int(height * zoom_factor)
new_width = int(width * zoom_factor)
img_zoomed = cv2.resize(img, (new_width, new_width))

# Cropper le centre
start_y = (new_height - height) // 2
start_x = (new_width - width) // 2
img_zoomed = img_zoomed[start_y:start_y+height, start_x:start_x+width]
```

### Bruit (Gaussian)
```python
import cv2
import numpy as np

noise = np.random.normal(0, 25, img.shape)
img_noisy = cv2.add(img.astype(float), noise)
img_noisy = np.clip(img_noisy, 0, 255).astype('uint8')
```

### Flou (Blur)
```python
import cv2

# Gaussian Blur
img_blurred = cv2.GaussianBlur(img, (5, 5), 0)

# Motion Blur (effet de mouvement)
kernel_size = 15
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
img_motion = cv2.blur(img, (kernel_size, kernel_size))
```

### Ajustement de contraste et luminosité
```python
import cv2
import numpy as np

# y = ax + b
# a = contraste, b = luminosité
alpha = 1.2  # Contraste
beta = 30    # Luminosité

img_adjusted = cv2.convertScaleAbs(img * alpha + beta)
```

## 6. Charger des datasets d'images

### Charger depuis un dossier
```python
import os
import cv2
import numpy as np
from pathlib import Path

def load_images_from_folder(folder_path, target_size=(224, 224)):
    """Charger toutes les images d'un dossier"""
    images = []
    labels = []
    
    for class_idx, class_folder in enumerate(sorted(os.listdir(folder_path))):
        class_path = os.path.join(folder_path, class_folder)
        
        if not os.path.isdir(class_path):
            continue
        
        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)
            
            # Charger et redimensionner
            img = cv2.imread(img_path)
            if img is None:
                continue
            
            img = cv2.resize(img, target_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            images.append(img)
            labels.append(class_idx)
    
    return np.array(images), np.array(labels)

# Utilisation
X, y = load_images_from_folder('path/to/dataset', target_size=(224, 224))
print(f"Loaded {X.shape[0]} images with shape {X.shape}")
```

### Avec augmentation de données
```python
import os
import cv2
import numpy as np
from sklearn.utils import shuffle

def load_and_augment_images(folder_path, target_size=(224, 224), augment=True):
    """Charger les images avec augmentation optionnelle"""
    images = []
    labels = []
    
    for class_idx, class_folder in enumerate(sorted(os.listdir(folder_path))):
        class_path = os.path.join(folder_path, class_folder)
        
        if not os.path.isdir(class_path):
            continue
        
        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)
            img = cv2.imread(img_path)
            
            if img is None:
                continue
            
            img = cv2.resize(img, target_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img)
            labels.append(class_idx)
            
            # Augmentation : ajouter variations
            if augment:
                # Flip horizontal
                img_flipped = cv2.flip(img, 1)
                images.append(img_flipped)
                labels.append(class_idx)
                
                # Rotation légère
                h, w = img.shape[:2]
                M = cv2.getRotationMatrix2D((w//2, h//2), 15, 1)
                img_rotated = cv2.warpAffine(img, M, (w, h))
                images.append(img_rotated)
                labels.append(class_idx)
    
    X = np.array(images)
    y = np.array(labels)
    
    # Mélanger
    X, y = shuffle(X, y)
    
    return X, y

# Utilisation
X, y = load_and_augment_images('path/to/dataset', augment=True)
print(f"Loaded {X.shape[0]} images (with augmentation)")
```

## 7. Detecter les objets (détection basique)

### Edge Detection (Canny)
```python
import cv2

img = cv2.imread('image.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Canny edge detection
edges = cv2.Canny(gray, 100, 200)

plt.imshow(edges, cmap='gray')
plt.title('Edges')
plt.show()
```

### Détection de contours
```python
import cv2

img = cv2.imread('image.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Détection de contours
contours, hierarchy = cv2.findContours(gray, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

# Dessiner les contours
img_contours = img.copy()
cv2.drawContours(img_contours, contours, -1, (0, 255, 0), 2)

plt.imshow(cv2.cvtColor(img_contours, cv2.COLOR_BGR2RGB))
plt.show()
```

## 8. Exemple complet : Pipeline de traitement

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def preprocess_dataset(dataset_path, target_size=(224, 224)):
    """Pipeline complet de prétraitement"""
    
    print("Loading images...")
    images = []
    labels = []
    class_names = []
    
    for class_idx, class_name in enumerate(sorted(os.listdir(dataset_path))):
        class_path = os.path.join(dataset_path, class_name)
        if not os.path.isdir(class_path):
            continue
        
        class_names.append(class_name)
        
        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)
            
            # Charger
            img = cv2.imread(img_path)
            if img is None:
                continue
            
            # Redimensionner
            img = cv2.resize(img, target_size)
            
            # Convertir BGR -> RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Normaliser
            img = img.astype('float32') / 255.0
            
            images.append(img)
            labels.append(class_idx)
    
    X = np.array(images)
    y = np.array(labels)
    
    # Division train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    print(f"Classes: {class_names}")
    
    return X_train, X_test, y_train, y_test, class_names

# Utilisation
X_train, X_test, y_train, y_test, classes = preprocess_dataset('data/banana_sushi')
```

## 9. Afficher des grilles d'images

```python
import matplotlib.pyplot as plt

def plot_image_grid(images, labels, class_names, rows=3, cols=3):
    """Afficher une grille d'images avec labels"""
    fig, axes = plt.subplots(rows, cols, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx in range(rows * cols):
        ax = axes[idx]
        ax.imshow(images[idx])
        ax.set_title(f"Label: {class_names[labels[idx]]}")
        ax.axis('off')
    
    plt.tight_layout()
    plt.show()

# Utilisation
plot_image_grid(X_train, y_train, classes, rows=3, cols=3)
```

## 10. Bonnes pratiques

1. **Toujours normaliser** les pixels avant deep learning (0-1 ou standardiser)
2. **Redimensionner uniformément** pour compatibilité réseau
3. **Augmenter les données** pour éviter l'overfitting
4. **Gérer les formats** : OpenCV = BGR, PIL/Matplotlib = RGB
5. **Utiliser des interpolations appropriées** : INTER_LINEAR rapide, INTER_CUBIC meilleur qualité
6. **Documenter les transformations** appliquées aux images
7. **Valider visuellement** les images après traitement
8. **Optimiser la mémoire** : ne pas charger tout d'un coup pour gros datasets (utiliser générateurs)