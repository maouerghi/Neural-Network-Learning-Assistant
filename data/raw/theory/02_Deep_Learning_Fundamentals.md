# Deep Learning Fundamentals

## Table of Contents
1. [Introduction to Deep Learning](#introduction)
2. [Neural Networks Basics](#neural-networks)
3. [Activation Functions](#activation-functions)
4. [Loss Functions](#loss-functions)
5. [Optimization Algorithms](#optimization)
6. [Backpropagation](#backpropagation)
7. [Regularization Techniques](#regularization)
8. [Batch Normalization](#batch-normalization)

---

## Introduction to Deep Learning {#introduction}

Deep learning is a subset of machine learning based on artificial neural networks with multiple layers (hence "deep"). It automatically learns hierarchical representations of data without explicit feature engineering.

### What Makes Deep Learning Powerful?

1. **Automatic Feature Learning**: Discovers useful features from raw data
2. **Hierarchical Representations**: Lower layers learn simple features, higher layers learn complex patterns
3. **Scalability**: Performs better with more data and computational resources
4. **Flexibility**: Works across diverse domains (vision, language, audio, etc.)

### Deep Learning vs Traditional ML

| Aspect | Traditional ML | Deep Learning |
|--------|---|---|
| Feature Engineering | Manual | Automatic |
| Data Requirements | Moderate | Large |
| Computational Needs | Low | High (GPUs/TPUs) |
| Interpretability | Good | Poor (Black box) |
| Performance | Good on structured data | Excellent on unstructured data |

### Applications

- **Computer Vision**: Image recognition, object detection, segmentation
- **Natural Language Processing**: Translation, text generation, sentiment analysis
- **Speech Recognition**: Audio-to-text conversion
- **Recommendation Systems**: Personalized suggestions
- **Autonomous Systems**: Self-driving cars, robotics
- **Game Playing**: AlphaGo, AlphaZero

---

## Neural Networks Basics {#neural-networks}

### Biological Inspiration

A neuron in the brain:
- Receives signals from other neurons through dendrites
- Processes signals in the cell body
- Sends output through the axon to other neurons

### Artificial Neuron (Perceptron)

```
Output = f(w₁x₁ + w₂x₂ + ... + wₙxₙ + b)

Where:
- x₁, x₂, ..., xₙ are inputs
- w₁, w₂, ..., wₙ are weights
- b is bias
- f is activation function
```

### Perceptron Learning Rule

```
weight_update = learning_rate × error × input
w_new = w_old + weight_update
```

### Multi-Layer Perceptron (MLP)

Structure:
- **Input Layer**: Receives raw features
- **Hidden Layers**: Process features through non-linear transformations
- **Output Layer**: Produces predictions

```
Layer 0 (Input):  [x₁, x₂, x₃]
          ↓
Layer 1 (Hidden): [h₁, h₂, h₃, h₄]
          ↓
Layer 2 (Output): [y₁, y₂]
```

### Forward Pass

```
z¹ = W¹x + b¹           # Linear transformation
a¹ = activation(z¹)    # Non-linear activation
z² = W²a¹ + b²
a² = activation(z²)
...
output = a^L           # Final output
```

### Network Capacity

- **Width**: Number of neurons per layer
- **Depth**: Number of layers
- **Deeper networks** can learn more complex functions with fewer parameters
- **But**: Deeper = harder to train (vanishing gradients)

---

## Activation Functions {#activation-functions}

Activation functions introduce non-linearity, enabling neural networks to learn complex patterns.

### Linear Activation

```
f(x) = x
```

**Problems**:
- Multiple linear layers = single linear transformation
- Cannot learn non-linear patterns
- Not used in hidden layers

### Sigmoid

```
σ(x) = 1 / (1 + e^(-x))
```

**Range**: (0, 1)

**Properties**:
- S-shaped curve
- Smooth gradient
- Historically popular for binary classification

**Disadvantages**:
- Vanishing gradient problem (gradient ≈ 0 at extremes)
- Not zero-centered (slows convergence)
- Computationally expensive

### Tanh (Hyperbolic Tangent)

```
tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))
         = 2σ(2x) - 1
```

**Range**: (-1, 1)

**Advantages over Sigmoid**:
- Zero-centered output (faster convergence)
- Stronger gradients
- Better for hidden layers

**Disadvantages**:
- Still suffers from vanishing gradient
- Computationally expensive

### ReLU (Rectified Linear Unit)

```
f(x) = max(0, x)
```

**Properties**:
- Simple and efficient
- Computationally cheap
- Alleviates vanishing gradient problem

**Advantages**:
- Faster training
- Encourages sparse activation (many neurons inactive)
- Scales well with network depth

**Disadvantages**:
- **Dying ReLU Problem**: Neurons can get stuck outputting 0
  - Occurs when weight updates lead to inputs always < 0
  - Neuron stops learning

### Leaky ReLU

```
f(x) = x if x > 0 else αx  (where 0 < α < 1, typically 0.01)
```

**Advantages**:
- Allows small negative gradient
- Prevents dying ReLU problem
- No computational overhead

### ELU (Exponential Linear Unit)

```
f(x) = x if x > 0 else α(e^x - 1)
```

**Properties**:
- Smooth for negative values
- Closer to zero mean outputs
- Helps with vanishing gradient

### GELU (Gaussian Error Linear Unit)

```
f(x) = x × Φ(x)

Where Φ(x) is the cumulative distribution function of standard normal
```

**Used in**: Modern transformers (BERT, GPT)

**Advantages**:
- Smooth approximation of ReLU
- Better performance in deep networks

### Swish (Sigmoid-Weighted Linear Unit)

```
f(x) = x × sigmoid(βx)
```

**Properties**:
- Smooth and non-monotonic
- Self-gated mechanism
- Used in modern architectures

### SoftMax

Used in output layer for multi-class classification:

```
softmax(z_i) = e^(z_i) / Σⱼ e^(z_j)
```

**Properties**:
- Outputs probability distribution
- Sum of outputs = 1
- Enables multi-class classification

### Choosing Activation Functions

**Current best practices**:
- **Hidden Layers**: ReLU, Leaky ReLU, or GELU
- **Output Layer (Regression)**: Linear
- **Output Layer (Binary Classification)**: Sigmoid
- **Output Layer (Multi-class)**: Softmax
- **Modern Networks**: GELU or Swish

---

## Loss Functions {#loss-functions}

Loss function measures how well the model's predictions match target values.

### Regression Loss Functions

#### Mean Squared Error (MSE)

```
L = (1/n) × Σ(y_pred - y_true)²
```

**Properties**:
- Penalizes large errors quadratically
- Sensitive to outliers
- Differentiable everywhere

#### Mean Absolute Error (MAE)

```
L = (1/n) × Σ|y_pred - y_true|
```

**Properties**:
- Linear penalty for errors
- More robust to outliers than MSE
- Non-smooth at zero

#### Huber Loss

```
L = {
  0.5(y - y_pred)²           if |y - y_pred| ≤ δ
  δ(|y - y_pred| - 0.5δ)     otherwise
}
```

**Advantages**:
- Combines benefits of MSE and MAE
- Robust to outliers
- Smooth everywhere

### Classification Loss Functions

#### Binary Cross-Entropy (BCE)

```
L = -[y × log(p) + (1-y) × log(1-p)]

Where:
- y is true label (0 or 1)
- p is predicted probability
```

**Properties**:
- Measures divergence between distributions
- Penalizes confident wrong predictions heavily
- Range: [0, ∞)

#### Categorical Cross-Entropy

```
L = -Σᵢ yᵢ × log(p_i)

Where:
- yᵢ is true one-hot encoded label
- p_i is predicted probability for class i
```

**Usage**: Multi-class classification with softmax output

#### Sparse Categorical Cross-Entropy

```
L = -log(p_true_class)
```

**Difference from Categorical**:
- Takes integer class labels instead of one-hot encoded
- Saves memory for large number of classes

#### Focal Loss

```
L = -αt(1 - p_t)^γ log(p_t)
```

**Purpose**: Addresses class imbalance
- Focuses on hard examples
- Down-weights easy examples
- Used in object detection

### Ranking/Metric Loss Functions

#### Contrastive Loss

```
L = y × d² + (1-y) × max(0, m - d)²

Where:
- d is distance between samples
- m is margin
- y indicates if samples are similar (1) or dissimilar (0)
```

#### Triplet Loss

```
L = max(0, d(anchor, positive) - d(anchor, negative) + margin)
```

**Purpose**: Learn embeddings where similar samples are close

### Choosing Loss Functions

- **Regression**: MSE (standard), MAE (robust), Huber (both)
- **Binary Classification**: BCE
- **Multi-class Classification**: Categorical Cross-Entropy
- **Class Imbalance**: Focal Loss, Weighted Cross-Entropy
- **Metric Learning**: Contrastive, Triplet Loss

---

## Optimization Algorithms {#optimization}

Optimization finds weights that minimize the loss function.

### Gradient Descent

```
w_new = w_old - learning_rate × ∇L(w_old)
```

**Learning Rate**:
- Too small: Slow training, may get stuck
- Too large: Overshooting, divergence
- Typical range: 0.001 to 0.1

### Variants of Gradient Descent

#### Batch Gradient Descent (BGD)

- Uses entire dataset for one update
- Very stable, but slow
- Good for small datasets

#### Stochastic Gradient Descent (SGD)

```
w_new = w_old - learning_rate × ∇L(w_i)  # Single sample
```

- Updates using one sample at a time
- Much faster but noisier
- Better convergence in practice

#### Mini-Batch Gradient Descent

```
w_new = w_old - learning_rate × ∇L(batch)  # Batch of 32-128 samples
```

- Balance between BGD and SGD
- **Industry standard** for deep learning
- Typical batch sizes: 32, 64, 128, 256

### Advanced Optimizers

#### Momentum

```
v_t = β × v_{t-1} + (1-β) × ∇L(w)
w_new = w_old - learning_rate × v_t
```

**Benefits**:
- Accumulates gradient direction
- Faster convergence
- Less sensitive to noise
- Typical β: 0.9

#### Nesterov Momentum

```
v_t = β × v_{t-1} - learning_rate × ∇L(w - β × v_{t-1})
w_new = w_old + v_t
```

**Improvement**: Look ahead before taking step

#### AdaGrad (Adaptive Gradient)

```
g_t = ∇L(w_t)
r_t = r_{t-1} + g_t²
w_new = w_old - (learning_rate / sqrt(r_t + ε)) × g_t
```

**Properties**:
- Adapts learning rate per parameter
- Large gradients → small updates
- Small gradients → large updates
- Problem: Learning rate decreases monotonically

#### RMSprop

```
r_t = β × r_{t-1} + (1-β) × g_t²
w_new = w_old - (learning_rate / sqrt(r_t + ε)) × g_t
```

**Improvement over AdaGrad**:
- Exponential moving average instead of accumulation
- Learning rate doesn't monotonically decrease
- Typical β: 0.9

#### Adam (Adaptive Moment Estimation)

```
m_t = β₁ × m_{t-1} + (1-β₁) × g_t           # First moment (mean)
v_t = β₂ × v_{t-1} + (1-β₂) × g_t²         # Second moment (variance)
m̂_t = m_t / (1 - β₁^t)                     # Bias correction
v̂_t = v_t / (1 - β₂^t)
w_new = w_old - learning_rate × m̂_t / (sqrt(v̂_t) + ε)
```

**Default Parameters**: β₁ = 0.9, β₂ = 0.999, ε = 1e-8

**Why Popular**:
- Combines momentum and adaptive learning rates
- Works well across domains
- Robust to hyperparameters
- **Most commonly used in practice**

### Optimizer Comparison

| Optimizer | Speed | Generalization | Robustness |
|-----------|-------|-----------------|-----------|
| SGD + Momentum | Medium | Excellent | Good |
| AdaGrad | Fast | Good | Poor (LR decay) |
| RMSprop | Fast | Good | Good |
| Adam | Fast | Good | Excellent |

---

## Backpropagation {#backpropagation}

Backpropagation is the algorithm for computing gradients efficiently in neural networks.

### Chain Rule Foundation

```
dy/dx = dy/du × du/dx
```

For complex functions:

```
∂L/∂w = ∂L/∂y × ∂y/∂z × ∂z/∂w
```

### Forward Pass

```
Input x → Layer 1 → Layer 2 → ... → Layer L → Output ŷ
```

### Backward Pass

```
Output Error → Layer L → Layer L-1 → ... → Layer 1 → Input

Compute gradients for each layer:
∂L/∂w_i, ∂L/∂b_i
```

### Computational Complexity

```
Forward Pass: O(n)
Backward Pass: O(n) × constant factor ≈ 2-3× forward cost
Total: ~3× cost of forward pass
```

### Why Backpropagation Works

1. **Efficiency**: Reuses intermediate computations
2. **Automatic**: No manual gradient derivation needed
3. **Exact**: Computes exact gradients (not approximations)
4. **Scalability**: Works for networks with millions of parameters

### Challenges

#### Vanishing Gradient Problem

In deep networks with sigmoid/tanh:

```
∂L/∂w¹ = ∂L/∂y × ∂y/∂z^L × ∂z^L/∂a^L-1 × ... × ∂z²/∂w¹
```

Each term is < 1, product → 0 as network deepens

**Solutions**:
- ReLU activation
- Batch normalization
- Skip connections (ResNets)
- Careful weight initialization

#### Exploding Gradient Problem

In some architectures, gradients multiply and grow exponentially

**Solutions**:
- Gradient clipping
- Weight initialization
- Batch normalization

---

## Regularization Techniques {#regularization}

Regularization prevents overfitting by constraining model complexity.

### L1 Regularization (Lasso)

```
L_total = L_data + λ × Σ|w|
```

**Effect**:
- Encourages sparse weights (many zeros)
- Feature selection
- Can eliminate less important features

### L2 Regularization (Ridge)

```
L_total = L_data + λ × Σ w²
```

**Effect**:
- Encourages small weights
- Smoother decision boundaries
- All features contribute slightly

### L1 vs L2

| Aspect | L1 | L2 |
|--------|-----|-----|
| Sparsity | Yes | No |
| Computation | Slower | Faster |
| Feature Selection | Automatic | Manual |
| Use Case | High-dimensional data | General purpose |

### Dropout

```
During training:
- Randomly deactivate units with probability p
- Scale remaining activations by 1/(1-p)

During inference:
- Use all units (no dropout)
```

**Intuition**:
- Prevents co-adaptation of features
- Network learns robust, redundant representations
- Ensemble of many thinned networks

**Typical dropout rates**: 0.5 for hidden layers, 0 for output

### Early Stopping

```
For each epoch:
  Train on training set
  Evaluate on validation set
  If validation loss increases:
    Stop training
    Return best model
```

**Benefits**:
- Prevents overfitting
- Automatic tuning of training duration
- Computationally efficient

### Data Augmentation

```
Original training set → Apply transformations → Larger effective dataset

Examples:
- Images: Rotation, flipping, cropping, color jittering
- Text: Back-translation, synonym replacement, paraphrasing
- Audio: Pitch shifting, time stretching, adding noise
```

**Benefits**:
- Increases dataset size
- Teaches model robustness to variations
- Improves generalization

### Weight Initialization

Proper initialization speeds training and prevents gradient problems:

#### Xavier/Glorot Initialization

```
w ~ Uniform[-√(6/(n_in + n_out)), √(6/(n_in + n_out))]
```

**For**: Sigmoid, tanh activations

#### He Initialization

```
w ~ Normal(0, √(2/n_in))
```

**For**: ReLU activations

**Principle**: Maintain consistent variance across layers

---

## Batch Normalization {#batch-normalization}

Normalizes layer inputs to have zero mean and unit variance.

### Algorithm

```
For each mini-batch B:
  1. Compute mini-batch mean:     μ_B = (1/m) Σ x_i
  2. Compute mini-batch variance: σ²_B = (1/m) Σ (x_i - μ_B)²
  3. Normalize:                   x̂_i = (x_i - μ_B) / √(σ²_B + ε)
  4. Scale and shift:             y_i = γ × x̂_i + β
  
  Where γ and β are learnable parameters
```

### Benefits

1. **Faster Training**: Allows higher learning rates
2. **Reduced Sensitivity**: Less dependent on weight initialization
3. **Regularization Effect**: Acts as mild regularizer
4. **Gradient Flow**: Alleviates vanishing gradient problem
5. **Enables Deeper Networks**: Makes very deep networks trainable

### Inference vs Training

**Training**: Uses batch statistics (mean and variance from current batch)

**Inference**: Uses population statistics
- Maintain running mean and variance during training
- Use accumulated statistics at test time

### Variants

#### Layer Normalization

```
Normalize over features instead of batch
y_i = γ × (x_i - mean_features) / sqrt(var_features + ε) + β
```

**Advantages**:
- Works with batch size 1
- Independent of batch size
- Used in Transformers

#### Instance Normalization

Normalize per sample per feature - used in style transfer

#### Group Normalization

Normalize groups of channels - good for small batch sizes

---

## Summary

Deep learning fundamentals consist of:

1. **Neural Network Architecture**: How layers connect and process information
2. **Activation Functions**: Non-linearity enabling complex pattern learning
3. **Loss Functions**: Measuring prediction error for specific tasks
4. **Optimization**: Updating weights to minimize loss
5. **Backpropagation**: Efficiently computing gradients
6. **Regularization**: Preventing overfitting
7. **Normalization**: Stabilizing training

Mastering these concepts is essential for building effective deep learning systems.
