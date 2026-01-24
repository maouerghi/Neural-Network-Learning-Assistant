# Convolutional Neural Networks (CNNs)

## Table of Contents
1. [CNN Fundamentals](#fundamentals)
2. [Core Layers](#layers)
3. [Classic Architectures](#architectures)
4. [Modern CNN Models](#modern-models)
5. [Applications](#applications)

---

## CNN Fundamentals {#fundamentals}

### Why CNNs for Images?

Images have unique properties:
- **Spatial Structure**: Neighboring pixels are related
- **Translation Invariance**: Same object looks same anywhere in image
- **Hierarchical Features**: Simple edges → textures → objects

**Traditional Fully Connected Networks**:
- Don't exploit spatial structure
- Huge number of parameters
- Computationally expensive

**CNNs**:
- Exploit spatial locality through local connectivity
- Share weights (convolutional filters)
- Much fewer parameters
- Computationally efficient

### Local Connectivity

Each neuron connects only to local region of previous layer:

```
Receptive Field: The region of input that affects a neuron's output

Layer 1:    [pixel1, pixel2, pixel3, ...]
             ↓  ↓  ↓
Neuron:     [Convolution operation]
```

---

## Core Layers {#layers}

### Convolutional Layer

#### Operation

```
Input: Image or feature map of size (H, W, C_in)
Kernel: Filter of size (K, K, C_in)
Output: Feature map of size (H_out, W_out, C_out)

For each position (i, j):
    output[i,j] = Σ(kernel ⊙ input[i:i+K, j:j+K]) + bias
    
Where ⊙ is element-wise multiplication
```

#### Key Parameters

**1. Kernel/Filter Size (K)**
- Common sizes: 1×1, 3×3, 5×5, 7×7
- Larger kernel: Larger receptive field, more parameters
- Typical: 3×3 (good balance of efficiency and field size)

**2. Stride (S)**

```
How many pixels the kernel moves each step

output_size = ⌊(input_size - kernel_size) / stride⌋ + 1
```

- Stride=1: Dense output, more computation
- Stride=2: Half spatial dimensions, fewer parameters
- Typical: 1 or 2

**3. Padding (P)**

```
Adding zeros around input borders

output_size = ⌊(input_size - kernel_size + 2×padding) / stride⌋ + 1
```

**Types**:
- **Valid/No padding**: Output smaller than input
- **Same/Zero padding**: Output same size as input

**Purpose**: Preserve spatial dimensions, use edge information

**4. Number of Filters**
- Each filter learns different feature
- More filters → more features but more computation
- Typically increases with depth (32 → 64 → 128)

#### Example Convolution

```
Input (3×3):          Kernel (2×2):       Output (2×2):
[1  2  3]             [1  0]              [1×1+2×0+4×1+5×0 = 5]
[4  5  6]             [1  1]              [2×1+3×0+5×1+6×1 = 11]
[7  8  9]                                 [4×1+5×0+7×1+8×1 = 20]
                                          [5×1+6×0+8×1+9×1 = 28]
```

### Pooling Layer

Reduces spatial dimensions while preserving important information.

#### Max Pooling

```
For each region:
    output = max(region_values)
```

**Purpose**:
- Reduces computation for next layers
- Provides translation invariance
- Highlights strongest features

**Example** (2×2 pooling, stride=2):
```
Input:                Max Pool Output:
[1  2]  [3  4]        [2  4]
[5  6]  [7  8]        [8  9]

[9  10] [11 12]
```

#### Average Pooling

```
output = average(region_values)
```

**Comparison**:
- **Max Pooling**: Keeps strongest activation, loses details
- **Average Pooling**: Smoother representation, keeps overall pattern

**Modern Trend**: Less pooling, more strided convolutions

### Normalization Layers

#### Batch Normalization in CNNs

```
For each channel:
    Normalize across spatial dimensions and batch
    y = γ × (x - μ) / √(σ² + ε) + β
```

**Benefits**:
- Faster training
- Better generalization
- Allows higher learning rates

#### Other Normalization

**Layer Normalization**: Normalize across channels

**Instance Normalization**: Normalize per sample per channel (style transfer)

**Group Normalization**: Normalize groups of channels

### Fully Connected Layer

After convolutions:

```
Flatten feature maps → Dense layer

Example:
3×3×64 feature map → 576 dimensional vector → Dense(128) → Dense(10)
```

**Purpose**: Combine spatial features for final classification

---

## Classic Architectures {#architectures}

### LeNet-5 (1998)

First successful CNN, used for digit recognition:

```
Input (32×32)
  ↓
Conv(6 filters, 5×5) → ReLU → Pool(2×2)
  ↓
Conv(16 filters, 5×5) → ReLU → Pool(2×2)
  ↓
Flatten → Dense(120) → Dense(84) → Dense(10)
```

**Innovations**:
- Demonstrated CNN effectiveness
- Layer stacking
- Use of activation functions

### AlexNet (2012)

Won ImageNet competition, sparked deep learning revolution:

```
Input (224×224×3)
  ↓
Conv(96 filters, 11×11, stride=4) → ReLU → Pool(3×3, stride=2)
  ↓
Conv(256 filters, 5×5, pad=2) → ReLU → Pool(3×3, stride=2)
  ↓
Conv(384 filters, 3×3, pad=1) → ReLU
  ↓
Conv(384 filters, 3×3, pad=1) → ReLU
  ↓
Conv(256 filters, 3×3, pad=1) → ReLU → Pool(3×3, stride=2)
  ↓
Flatten → Dense(4096) → ReLU → Dropout(0.5)
       → Dense(4096) → ReLU → Dropout(0.5)
       → Dense(1000)
```

**Key Innovations**:
- Very deep for the time (8 layers)
- Used ReLU activation (faster training)
- Dropout for regularization
- GPU training
- Data augmentation

**Impact**: Showed deep networks beat hand-crafted features

### VGG-16/19 (2014)

Showed importance of network depth:

```
Architecture: Stacking of 3×3 convolutions

Input (224×224×3)
  ↓
Block 1: Conv(64, 3×3) × 2 → Pool
Block 2: Conv(128, 3×3) × 2 → Pool
Block 3: Conv(256, 3×3) × 3 → Pool
Block 4: Conv(512, 3×3) × 3 → Pool
Block 5: Conv(512, 3×3) × 3 → Pool
  ↓
Flatten → Dense(4096) → Dense(4096) → Dense(1000)
```

**Key Insights**:
- Smaller 3×3 filters better than larger filters
- Depth (16-19 layers) crucial for performance
- Uniform architecture principle
- Transfer learning capabilities

### GoogLeNet/Inception (2014)

Introduced multi-scale feature extraction:

```
Inception Module:
        Input
    ↙  ↓  ↓  ↘
   1×1 3×3 5×5 Pool
    ↓  ↓  ↓  ↓
  [All concatenated]
```

**Benefits**:
- Captures features at multiple scales simultaneously
- Reduces computational cost
- Better information flow
- 22 layers but efficient

### ResNet (2015)

Revolutionary: Skip connections enable very deep networks

```
Traditional Block:
    Input → Conv → ReLU → Conv → Output
    
Residual Block:
    Input ─→ [Conv → ReLU → Conv] ┐
             └─ (Add) ──→ ReLU → Output

Output = ReLU(Conv(Conv(Input)) + Input)
```

**Why Revolutionary**:
- Enables training of 152+ layer networks
- Solves vanishing gradient through skip connections
- Proves deeper isn't always harder
- Simple yet powerful idea

**Variants**:
- ResNet-18, 34, 50, 101, 152
- Larger numbers = more layers/parameters
- ResNet-50 is common baseline

### DenseNet (2016)

Dense connections between layers:

```
Each layer inputs all previous feature maps
    
x_ℓ = H_ℓ([x_0, x_1, ..., x_{ℓ-1}])

Where [·] is concatenation
```

**Advantages**:
- Feature reuse
- Fewer parameters than ResNet
- Better gradient flow
- Regularization effect

### MobileNet (2017)

Efficient CNN for mobile devices:

```
Depthwise Separable Convolution:
    Depthwise (per-channel) → Pointwise (1×1)
    
Much fewer parameters than standard convolution
```

**Tradeoff**: Accuracy vs efficiency

---

## Modern CNN Models {#modern-models}

### EfficientNet

Scales networks systematically:

```
Scale depth, width, and resolution proportionally
EfficientNet = Base Model scaled by (α, β, γ)

depth = 2^α × base_depth
width = 2^β × base_width
resolution = 2^γ × base_resolution
```

**Performance**: Better accuracy with fewer parameters

### Vision Transformer (ViT)

Applies Transformer to vision (2020):

```
1. Divide image into patches (16×16)
2. Embed patches linearly
3. Add positional embeddings
4. Pass through Transformer encoder
5. Use [CLS] token for classification
```

**Advantages**:
- Better with large datasets
- Competitive with CNNs
- More interpretable attention

### ConvNeXt

Modern CNN design with ResNet backbone:

```
Modernizes ResNet with:
- Larger kernels (7×7)
- Modern normalization (LayerNorm)
- Modern activations (GELU)
- Better training recipes
```

**Result**: Competitive with ViT, more efficient

---

## Applications {#applications}

### Image Classification

```
Input: Image
Output: Class probability
Task: Assign image to category
```

Example models: ResNet-50, EfficientNet-B7, ViT

### Object Detection

```
Input: Image
Output: Bounding boxes + class labels for objects
```

Architectures:
- **YOLO**: Fast, real-time
- **Faster R-CNN**: Accurate, slower
- **SSD**: Balance of speed and accuracy

### Semantic Segmentation

```
Input: Image (H × W)
Output: Label for each pixel (H × W)
Task: Classify every pixel
```

Architectures: FCN, U-Net, DeepLab

### Instance Segmentation

```
Input: Image
Output: Pixel-level masks for each object instance
Task: Segment individual objects
```

Architecture: Mask R-CNN

### Face Recognition

```
Input: Face image
Output: Face embedding/identity
Task: Verify or identify faces
```

Techniques: ArcFace, FaceNet, VGGFace

---

## Summary

CNNs revolutionized computer vision by:
- Exploiting spatial structure of images
- Sharing weights (fewer parameters)
- Stacking layers (hierarchical features)
- Achieving superhuman performance on visual tasks

Key concepts:
- Convolution operations and parameters
- Pooling and normalization
- Architecture design principles
- Modern efficient and transformer-based approaches

Understanding CNNs is fundamental for vision applications.
