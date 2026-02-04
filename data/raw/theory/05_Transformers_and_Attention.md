# Transformers and Attention Mechanisms

## Table of Contents
1. [Attention is All You Need](#attention-all)
2. [Self-Attention](#self-attention)
3. [Transformer Architecture](#architecture)
4. [Multi-Head Attention](#multi-head)
5. [Transformer Variants](#variants)
6. [Why Transformers Win](#why-transformers)

---

## Attention is All You Need {#attention-all}

### The Paper That Changed AI

"Attention is All You Need" (Vaswani et al., 2017) introduced the Transformer:

**Key Innovation**: Replace recurrence with pure attention

```
Old Paradigm: RNNs process sequentially
- Step 1: Process x_1
- Step 2: Process x_2 (depends on step 1)
- Step 3: Process x_3 (depends on step 2)
→ Can't parallelize, slow training

New Paradigm: Transformers use attention
- Attend to ALL positions simultaneously
- Fully parallelizable
- Much faster training
```

### Why This Matters

```
Example: Processing sequence "The cat sat on the mat"

RNN (Sequential):
Time Step 1: Process "The"       [Wait for step 1]
Time Step 2: Process "cat"       [Wait for step 2]
Time Step 3: Process "sat"       [Wait for step 3]
...
Total: 6 sequential steps (slow)

Transformer (Parallel):
All at once: Process all 6 words simultaneously
Query: What is each word attending to?
Key: Which words are relevant?
Value: What is their content?
→ All 6 words processed in parallel (fast)
```

---

## Self-Attention {#self-attention}

### Core Mechanism

Self-attention allows each word to attend to every other word:

```
Word_i attends to all words including itself
Learns how relevant each word is to Word_i
```

### Three Projections

```
Input: x (dimension d_model)

Query: Q = x × W_Q  (What am I looking for?)
Key:   K = x × W_K  (What information do I have?)
Value: V = x × W_V  (What should I output?)

Learnable projections with different roles
```

### Attention Computation

```
Step 1: Compute attention scores
    score(i, j) = Q_i · K_j
    
    Intuition: How relevant is word j to word i?
    Dot product measures similarity

Step 2: Normalize with softmax
    attention_weights = softmax(scores / sqrt(d_k))
    
    Why sqrt(d_k)? Prevents values from growing too large
    Softmax: converts to probability distribution

Step 3: Weighted sum of values
    output_i = Σ_j attention_weights(i,j) × V_j
    
    Weighted combination of all information
```

### Mathematical Formulation

```
Attention(Q, K, V) = softmax(Q × K^T / sqrt(d_k)) × V

Dimensions:
- Q: (seq_len, d_k)
- K: (seq_len, d_k)  
- V: (seq_len, d_v)
- Output: (seq_len, d_v)

For entire batch:
- Q: (batch_size, seq_len, d_k)
- K: (batch_size, seq_len, d_k)
- V: (batch_size, seq_len, d_v)
- Output: (batch_size, seq_len, d_v)
```

### Visual Example

```
Words: ["The", "cat", "sat"]

Query for "cat":
  Q_cat = embedding("cat") × W_Q
  
Keys from all words:
  K_the = embedding("The") × W_K
  K_cat = embedding("cat") × W_K
  K_sat = embedding("sat") × W_K

Scores:
  score(cat, The) = Q_cat · K_the = 0.1
  score(cat, cat) = Q_cat · K_cat = 0.8  ← Highest (attend to self)
  score(cat, sat) = Q_cat · K_sat = 0.3

After softmax:
  weight(cat, The) = 0.15
  weight(cat, cat) = 0.65
  weight(cat, sat) = 0.20

Output:
  output_cat = 0.15×V_The + 0.65×V_cat + 0.20×V_sat
```

### Why This Works

**Parallelizable**: All positions computed simultaneously

**Information Flow**:
```
Input: x
  ↓
Project: Q, K, V (parallelizable)
  ↓
Compute attention (parallelizable)
  ↓
Weighted sum (parallelizable)
  ↓
Output: updated representation
```

**Gradient Flow**: Attention weights provide direct paths for gradients

**Interpretable**: Attention weights show what model attends to

---

## Transformer Architecture {#architecture}

### Overall Structure

```
┌─────────────────────────────┐
│      Transformer Block      │
├─────────────────────────────┤
│  Input Embedding + Pos Enc  │
├─────────────────────────────┤
│  Multi-Head Self-Attention  │
│   + Layer Norm + Residual   │
├─────────────────────────────┤
│    Feed-Forward Network     │
│   + Layer Norm + Residual   │
├─────────────────────────────┤
│  (Repeat N times)           │
├─────────────────────────────┤
│  Output Projection          │
└─────────────────────────────┘
```

### Components

#### 1. Input Embedding

```
Input: Sequence of tokens [t_1, t_2, ..., t_n]
Output: Embeddings [e_1, e_2, ..., e_n]

Each token mapped to d_model dimensional vector
Learned embeddings during training
```

#### 2. Positional Encoding

Problem: Attention is permutation invariant
```
Input: [cat, sat, the]    or    [sat, the, cat]
Attention: Same weights regardless of order
Solution: Add position information

Sinusoidal Positional Encoding:
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

**Why Sinusoidal?**:
- Allows model to learn relative positions
- Extrapolates to longer sequences
- Differentiable

**Alternative**: Learned positional embeddings

#### 3. Encoder Stack

Each encoder layer contains:

```
Input x
  ↓
MultiHeadAttention(x, x, x)  [Self-attention]
  ↓
x_att = Dropout(x_att) + x  [Residual + Dropout]
  ↓
LayerNorm(x_att)
  ↓
FeedForward(x_ln)  [Dense layers with ReLU]
  ↓
x_ff = Dropout(x_ff) + x_ln  [Residual]
  ↓
Output = LayerNorm(x_ff)
```

**Typical**: 6 encoder layers (BERT has 12-24)

#### 4. Decoder Stack

Similar to encoder but with masking:

```
Inputs: 
- Previous tokens (encoded)
- Encoder outputs

Steps:
1. Masked Self-Attention (can't see future tokens)
2. Cross-Attention (attends to encoder output)
3. Feed-Forward Network
```

**Masked Self-Attention**:
```
Prevent attending to future tokens during training
Set attention scores to -∞ for future positions before softmax
```

**Cross-Attention**:
```
Query: From decoder
Key, Value: From encoder

Allows decoder to use encoder's representations
```

#### 5. Feed-Forward Network

```
FFN(x) = ReLU(x × W_1 + b_1) × W_2 + b_2

Typical dimensions:
- Input: d_model (512)
- Hidden: 4 × d_model (2048)
- Output: d_model (512)

Position-wise: Same FFN applied to each position
```

#### 6. Layer Normalization

```
LayerNorm(x) = (x - mean(x)) / sqrt(var(x) + ε)
               × γ + β

Normalize across feature dimension (not batch)
Different from BatchNorm

Benefits:
- Stabilizes training
- Works with any batch size
- Better gradient flow
```

#### 7. Residual Connections

```
x_out = Sublayer(x) + x

Why?
- Helps gradient flow through deep networks
- Easy to train very deep transformers
- Can skip layers if needed
```

---

## Multi-Head Attention {#multi-head}

### Motivation

Single attention might only capture one aspect:

```
Example: "bank account"
Head 1: Attends to "bank" ← Financial context
Head 2: Attends to "account" ← Numerical context
Both important for understanding
```

### Architecture

```
Input x (d_model = 512)
  ↓ Project to Q, K, V
  ├─→ Q, K, V (512 dim)
  │
  ├─ Split into 8 heads (64 dim each)
  │   Head 1: Q1, K1, V1 (64 dim)
  │   Head 2: Q2, K2, V2 (64 dim)
  │   ...
  │   Head 8: Q8, K8, V8 (64 dim)
  │
  ├─ Attention for each head
  │   head_i = Attention(Q_i, K_i, V_i)
  │
  ├─ Concatenate results (8 × 64 = 512 dim)
  │
  └─ Linear projection back to d_model
```

### Equations

```
head_i = Attention(Q_i, K_i, V_i)
       = softmax(Q_i K_i^T / sqrt(d_k)) V_i

MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O

Where:
- h = number of heads (typically 8)
- d_k = d_model / h (64 when d_model=512, h=8)
```

### Advantages

✓ **Multiple Representation Subspaces**: Different heads capture different relationships

✓ **Robustness**: One head missing is less critical

✓ **Redundancy**: Information spread across heads

✓ **Computational Efficiency**: Smaller d_k allows faster attention

### Effective Number of Heads

- Too few: Not enough diversity
- Too many: Redundancy, computational waste
- **Typical**: 8-16 heads

---

## Transformer Variants {#variants}

### Encoder-Only Transformers

**Examples**: BERT, RoBERTa, ALBERT

```
Architecture: Multiple encoder layers only

Use Case: Understanding/Classification
- Text classification
- Named entity recognition
- Question answering (reading comprehension)
- Semantic similarity

Characteristics:
- Bidirectional (can attend to past and future)
- Naturally suited for ranking tasks
- Training: Masked language modeling
```

### Decoder-Only Transformers

**Examples**: GPT, GPT-2, GPT-3, Claude

```
Architecture: Multiple decoder layers (with masking)

Use Case: Generation
- Text generation
- Machine translation (with modifications)
- Summarization
- Code generation

Characteristics:
- Unidirectional (can only attend to past)
- Auto-regressive (generates one token at a time)
- Training: Language modeling (predict next token)
```

### Encoder-Decoder Transformers

**Examples**: T5, BART, mBART

```
Architecture: Encoder stack + Decoder stack

Use Case: Sequence-to-Sequence
- Machine translation
- Summarization
- Question answering
- Paraphrase generation

Characteristics:
- Bidirectional encoder, unidirectional decoder
- Encoder processes full input, decoder generates output
- Explicit separation of input and output
```

### Vision Transformer (ViT)

Applies Transformer to computer vision:

```
1. Divide image into patches (16×16)
   Input: 224×224×3 image
   Output: 196 patches (196 = 14×14)

2. Project patches to embeddings
   Each patch flattened to 768 dimension

3. Add position embeddings
   Learn where each patch is

4. Pass through Transformer encoder
   
5. Use [CLS] token for classification
```

**Impact**: Shows Transformers not specific to NLP

---

## Why Transformers Win {#why-transformers}

### Parallelization

```
RNN: n time steps required for sequence of length n
     Cannot parallelize across time

Transformer: Can process all positions simultaneously
            O(1) depth for sequence operations
            Enables massive parallelization
```

**Training Speed**: 10-100× faster than RNNs

### Scalability

```
More data ──→ Larger model ──→ Better performance

RNNs: Limited by sequential bottleneck
Transformers: Leverage parallelism to scale

Model Size: 100M → 1B → 10B → 100B → 1T parameters
All practical with Transformers
```

### Long-Range Dependencies

```
RNNs: Gradients vanish over long distances
      Difficult to learn dependencies > 100 steps

Transformers: Direct attention to any position
             Learning long-range dependencies easy
             Effective context window: 2K-100K+ tokens
```

### Transfer Learning

```
Pre-training: Billions of tokens of text
Fine-tuning: Task-specific data (100-100K examples)

BERT: Better NLU on downstream tasks
GPT: Better generation on downstream tasks

RNNs: Harder to transfer effectively
```

### Interpretability

```
Attention weights show:
- What the model attends to
- Can visualize as heatmap

RNNs: Hidden states opaque
Transformers: Attention patterns interpretable
```

### Natural Language Fit

Transformers match NLP well:

```
Attention ≈ Linguistic dependencies
Multi-head ≈ Different linguistic phenomena
Positional Encoding ≈ Word order

(Not proven, but empirically works very well)
```

---

## Challenges and Limitations

### Computational Complexity

```
Attention Complexity: O(n²) in sequence length
Memory: O(n²)

Long sequences (10K+ tokens) become expensive
Solutions:
- Sparse attention patterns
- Linear attention approximations
- Hierarchical approaches
```

### Data Requirements

```
Transformers need large amounts of data
BERT: 3.3 billion words
GPT-3: 300 billion tokens

Small datasets: RNNs might still work better
```

### Lack of Inductive Bias

```
RNNs: Built-in sequential inductive bias
CNNs: Built-in spatial inductive bias
Transformers: Minimal inductive bias

Result: Transformers need more data to learn structure

Trade-off:
More data + Transformers > Less data + RNNs/CNNs
```

### Extrapolation

```
Trained on sequences of length 512
Test on sequences of length 1024

Transformers: May struggle (positional encoding not extrapolated)
RNNs: Better extrapolation capability

Recent: Rotary position embeddings, ALiBi improve extrapolation
```

---

## Modern Extensions

### Efficient Transformers

Address O(n²) complexity:

**Sparse Attention**:
- Only attend to nearby tokens or specific patterns
- O(n) or O(n log n) complexity

**Linear Attention**:
- Approximate softmax with linear operations
- O(n) complexity

**Hierarchical**:
- Summarize then refine (Longformer, BigBird)

### Extended Context

**Retrieval Augmented Generation (RAG)**:
- Retrieve relevant documents
- Attend to them in context

**Hierarchical Processing**:
- Process chunks independently
- Aggregate at higher level

### Multimodal Transformers

**Vision + Language**:
- Process images and text
- CLIP, ViLBERT, ALBEF

**Audio + Text**:
- Wav2Vec, HuBERT

**Video**:
- ViViT, TimeSformer

---

## Summary

Transformers revolutionized deep learning through:

1. **Parallelization**: Process sequences in parallel
2. **Scalability**: Enables billion+ parameter models
3. **Long-Range Modeling**: Natural attention to distant positions
4. **Interpretability**: Attention weights provide insights
5. **Generality**: Work across domains (NLP, Vision, Audio)

Key Components:
- Self-attention mechanism
- Multi-head attention
- Feed-forward networks
- Positional encoding
- Encoder/Decoder stacks

Dominates modern AI applications and continues to drive progress.
