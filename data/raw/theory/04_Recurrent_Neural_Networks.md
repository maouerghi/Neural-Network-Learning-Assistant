# Recurrent Neural Networks (RNNs) & Sequence Modeling

## Table of Contents
1. [Why RNNs?](#why-rnns)
2. [Basic RNN](#basic-rnn)
3. [LSTM](#lstm)
4. [GRU](#gru)
5. [Sequence-to-Sequence Models](#seq2seq)
6. [Bidirectional RNNs](#bidirectional)
7. [Applications](#applications)

---

## Why RNNs? {#why-rnns}

### Sequential Data Challenges

Not all data is independent and identically distributed:

**Sequential Data Examples**:
- Text: "The cat sat on the ___"  (Next word depends on previous)
- Time Series: Stock prices, weather, sensor data
- Audio: Speech, music
- Video: Frame-by-frame sequences

**Why Standard MLPs Fail**:
```
MLP treats inputs as independent:
Input: [word1, word2, word3] → Fixed size input
Problem: Can't handle variable length sequences
Problem: No temporal/sequential relationship learned
```

**Key Insight**: The same function applied to different time steps

### Recurrent Structure

```
RNN processes sequence step by step:

x₁ → [RNN Cell] → h₁
x₂ → [RNN Cell] → h₂ (uses h₁ as part of input)
x₃ → [RNN Cell] → h₃ (uses h₂ as part of input)
...

Current output depends on:
- Current input x_t
- Previous hidden state h_{t-1}
```

---

## Basic RNN {#basic-rnn}

### RNN Cell Equations

```
h_t = tanh(W_hh × h_{t-1} + W_xh × x_t + b_h)
y_t = W_hy × h_t + b_y

Where:
- h_t: Hidden state at time t
- x_t: Input at time t
- y_t: Output at time t
- W_hh: Weight for hidden-to-hidden
- W_xh: Weight for input-to-hidden
- W_hy: Weight for hidden-to-output
- b_h, b_y: Biases
```

### Information Flow

```
Past Information ──→ [Hidden State] ──→ Future Predictions
                         ↑
                    Current Input
```

The hidden state acts as memory, carrying information forward in time.

### Unfolded RNN

```
Folded (single step):        Unfolded (sequence):
    x_t ──┐                      x_1   x_2   x_3
          ↓                        ↓     ↓     ↓
    h_{t-1} → [RNN] → h_t     h_0 → [RNN] → h_1 → [RNN] → h_2 → [RNN] → h_3
                      ↓             ↓           ↓           ↓           ↓
                     y_t           y_1         y_2         y_3         y_4
```

Unfolding shows how the same RNN cell is applied repeatedly.

### Simple RNN Advantages

✓ Can process variable length sequences
✓ Can capture sequential dependencies
✓ Same weights used at each time step

### Simple RNN Disadvantages

✗ **Vanishing Gradient Problem**
- Gradients multiply across time steps
- In backprop: ∇ = ∂y/∂h_t × ∂h_t/∂h_{t-1} × ... × ∂h_1/∂h_0
- Each multiplication by derivative of tanh (< 1) → gradient shrinks
- After many steps: gradient ≈ 0, no weight updates

✗ **Exploding Gradient Problem**
- In some cases, gradients grow exponentially
- Causes unstable training, numerical overflow

✗ **Limited Long-Term Dependencies**
- Can't learn relationships > ~10-20 time steps apart

---

## LSTM (Long Short-Term Memory) {#lstm}

### Motivation

Designed to solve vanishing gradient and long-term dependency problems.

**Key Idea**: Separate memory (cell state) from hidden state

### LSTM Architecture

```
╔════════════════════════════════════════════════════════╗
║                                                        ║
║    Cell State (Constant Error Carousel)               ║
║         C_{t-1} ────────────→ C_t                    ║
║            ↑                      ↑                    ║
║            │ (forget gate)  (input gate)             ║
║            │      ×              +                     ║
║    ┌───────┴──────────────────────────────┐          ║
║    │                                      │          ║
║ h_{t-1} ────→ [Forget Gate] ────→ × ──┬──┴──→ +      ║
║    │                         C_{t-1}  │   I_t × N   ║
║    │                                  │              ║
║ x_t ──→ ◯ ──────────────────────────→ (stuff)      ║
║    │                                  │              ║
║    └──→ [Input Gate] ──→ tanh ────→ ×              ║
║         combined with x_t & h_{t-1}               ║
║                                                    ║
║    h_{t-1} ──→ [Output Gate] ─→ × ──→ h_t         ║
║    C_t ────→ tanh ──────────────→ ×               ║
╚════════════════════════════════════════════════════════╝
```

### LSTM Equations

```
Forget Gate (what to forget from C_{t-1}):
f_t = σ(W_f × [h_{t-1}, x_t] + b_f)

Input Gate (what new info to add):
i_t = σ(W_i × [h_{t-1}, x_t] + b_i)

New Cell Candidate:
C̃_t = tanh(W_C × [h_{t-1}, x_t] + b_C)

Cell State Update (with additive connections):
C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t

Output Gate (what to output):
o_t = σ(W_o × [h_{t-1}, x_t] + b_o)

Hidden State:
h_t = o_t ⊙ tanh(C_t)

Where:
- σ = sigmoid function (gates)
- ⊙ = element-wise multiplication
```

### Why LSTM Works

**1. Additive Connections**:
```
C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t
      └─ Forget ─┘  └─ Add ─┘

Instead of: C_t = tanh(inputs)
Derivative: ∂C_t/∂C_{t-1} ≈ f_t (can be close to 1!)
Gradients don't vanish as easily
```

**2. Multiplicative Gates**:
- Sigmoid outputs between 0 and 1
- Soft on/off switches (not binary)
- Allow smooth gradient flow

**3. Three Gates**:
- **Forget**: Delete irrelevant information
- **Input**: Add relevant information
- **Output**: Use cell state for computation

### Gate Mechanisms

#### Forget Gate

```
f_t = σ(W_f × [h_{t-1}, x_t] + b_f)

When f_t ≈ 1: Remember C_{t-1}
When f_t ≈ 0: Forget C_{t-1}

Example: Sentence boundary
"John went to Paris. He spoke..." 
Forget Gate forgets "John" when period encountered
```

#### Input Gate

```
i_t = σ(W_i × [h_{t-1}, x_t] + b_i)
C̃_t = tanh(W_C × [h_{t-1}, x_t] + b_C)
New Input = i_t ⊙ C̃_t

When i_t ≈ 1: Add new information
When i_t ≈ 0: Ignore new information
```

#### Output Gate

```
o_t = σ(W_o × [h_{t-1}, x_t] + b_o)
h_t = o_t ⊙ tanh(C_t)

When o_t ≈ 1: Use cell state for output
When o_t ≈ 0: Don't use cell state

Only relevant information outputs
```

### LSTM Advantages

✓ Solves vanishing gradient through additive connections
✓ Can learn long-term dependencies (100+ time steps)
✓ Three gates provide flexible information flow control
✓ Widely successful across many domains

### LSTM Disadvantages

✗ Complex (4× parameters of simple RNN)
✗ Slower training due to 4 gates
✗ Harder to interpret than simple RNNs
✗ Still can explode gradients (need clipping)

---

## GRU (Gated Recurrent Unit) {#gru}

### Motivation

Simplified LSTM with fewer parameters but similar performance.

### GRU Architecture

```
╔═══════════════════════════════════════╗
║    h_{t-1} ──→ [Reset Gate] ──┐     ║
║       ↓           ×           │     ║
║    x_t ──→ ◯ ──────────→ tanh ┤     ║
║       ↓           ↓           │     ║
║    [Update Gate] ─┬─────────→ +     ║
║       ↓           │                  ║
║    h_{t-1} ────→ × ──────→ +        ║
║                              ↓      ║
║                             h_t     ║
╚═══════════════════════════════════════╝
```

### GRU Equations

```
Reset Gate (whether to discard previous state):
r_t = σ(W_r × [h_{t-1}, x_t] + b_r)

Update Gate (how much to update):
z_t = σ(W_z × [h_{t-1}, x_t] + b_z)

Candidate Hidden State:
h̃_t = tanh(W × [r_t ⊙ h_{t-1}, x_t] + b)

Hidden State Update:
h_t = (1 - z_t) ⊙ h_{t-1} + z_t ⊙ h̃_t
    = h_{t-1} if z_t ≈ 0 (keep)
    = h̃_t if z_t ≈ 1 (update)
```

### GRU vs LSTM

| Aspect | LSTM | GRU |
|--------|------|-----|
| Gates | 3 | 2 |
| Parameters | 4× baseline | 3× baseline |
| Speed | Slower | Faster |
| Memory | More | Less |
| Long-term | Excellent | Excellent |
| Interpretability | Hard | Easier |
| When to use | Large data | Limited data |

**Practical**: GRU often sufficient, faster training

---

## Sequence-to-Sequence Models {#seq2seq}

### Architecture

```
Encoder: Processes input sequence
    x_1 → [RNN] → h_1
    x_2 → [RNN] → h_2
    ...
    x_n → [RNN] → h_n (context vector C = h_n)
    
Decoder: Generates output sequence from context
    C → [RNN] → y_1
    y_1 → [RNN] → y_2
    ...
    y_{n-1} → [RNN] → y_n
```

### Use Cases

**Machine Translation**:
```
Input: "Hello, how are you?" (English)
Encoder: Processes English sequence
Context: Vector C captures meaning
Decoder: Generates French translation
Output: "Bonjour, comment allez-vous?"
```

**Question Answering**:
```
Input: Context passage + Question
Encoder: Processes both
Decoder: Generates answer
```

**Text Summarization**:
```
Input: Long document
Encoder: Reads entire document
Decoder: Generates summary
```

### Problems with Basic Seq2Seq

✗ **Information Bottleneck**: All information compressed into single context vector C
✗ **Long Sequences**: Encoder struggles to retain information from beginning
✗ **Attention is Missing**: Decoder can't focus on relevant parts

---

## Attention Mechanism {#attention}

### Motivation

Decoder should focus on relevant parts of input, not entire sequence.

```
Traditional:
Input Sequence ──→ [Compress to C] ──→ Decoder

With Attention:
Input Sequence ──→ [Encoder] ──→ Attention Weights ──→ Weighted Input ──→ Decoder
```

### Bahdanau (Additive) Attention

```
For each decoder step:
  1. Compute relevance score for each encoder hidden state:
     e_i = v^T × tanh(W × [s_{t-1}, h_i])
     
  2. Normalize with softmax:
     α_i = softmax(e_i)
     
  3. Create weighted context:
     C_t = Σ_i α_i × h_i
     
  4. Use context with decoder:
     s_t = RNN(s_{t-1}, y_{t-1}, C_t)
```

### Scaled Dot-Product Attention

```
attention(Q, K, V) = softmax(Q × K^T / sqrt(d_k)) × V

Where:
- Q: Query (decoder)
- K: Key (encoder)
- V: Value (encoder)
```

### Attention Benefits

✓ Alleviates information bottleneck
✓ Enables long sequences
✓ Interpretable: Can see what model attends to
✓ Improves translation quality significantly

---

## Bidirectional RNNs {#bidirectional}

### Motivation

Sometimes we need context from both past and future:

```
Task: Sentiment analysis
"This movie is not good"
To classify sentiment, need to see both "good" and "not"
```

### Architecture

```
Forward RNN:  → → →  h_f_1, h_f_2, h_f_3
Input: a b c
Backward RNN: ← ← ←  h_b_1, h_b_2, h_b_3

Output: concat([h_f_i, h_b_i]) for each position
```

### Implementation

```
Process sequence left-to-right and right-to-left
Concatenate or combine both directions at each step
```

### Trade-offs

✓ Better context from both directions
✓ Better performance on many NLP tasks
✗ Can't be used for online/real-time processing
✗ Need entire sequence before output

**Use BiRNN for**: Offline tasks (classification, tagging)
**Use Uni-directional RNN for**: Streaming, generation tasks

---

## Applications {#applications}

### 1. Machine Translation

```
Input: Source language sentence
Output: Target language sentence

Model: Seq2Seq with Attention + Transformers
State-of-the-art: Neural Machine Translation (NMT)
```

### 2. Text Generation

```
Input: Prompt or seed text
Output: Continuation

Model: Language Model (RNN decoder)
Applications: Story generation, chatbots, code generation
```

### 3. Speech Recognition

```
Input: Audio signal
Output: Text transcript

Model: RNN encoder of audio + attention
Modern: Hybrid with CNNs for feature extraction
```

### 4. Named Entity Recognition

```
Input: "John Smith works at Google in New York"
Output: PER/ORG/LOC tags for each word

Model: BiLSTM with CRF
```

### 5. Time Series Forecasting

```
Input: Previous T time steps
Output: Next K time steps

Model: LSTM/GRU encoder-decoder
Applications: Stock prices, weather, load forecasting
```

### 6. Video Understanding

```
Input: Video frames
Output: Action classification or description

Model: CNN for frame features + RNN for temporal modeling
```

### 7. Sentiment Analysis

```
Input: Text review
Output: Sentiment score

Model: BiLSTM with final hidden state
```

---

## Modern Alternatives

While RNNs revolutionized sequence modeling, **Transformers** (attention-only) now dominate:

```
RNNs: Process sequentially (slow, can parallelize)
Transformers: Process in parallel (fast, scalable)

RNN: Better for true sequential patterns
Transformer: Better for large-scale, diverse data
```

Most modern NLP uses Transformers, but RNNs remain important for:
- Streaming/online settings
- Long sequences with limited compute
- Applications requiring strict sequential processing

---

## Summary

**RNNs enable**:
- Processing variable-length sequences
- Learning sequential dependencies
- Modeling temporal patterns

**Key architectures**:
- **Basic RNN**: Simple but suffers gradient problems
- **LSTM**: Solves vanishing gradients, learns long-term dependencies
- **GRU**: Simplified LSTM, similar performance
- **Seq2Seq + Attention**: Powerful for translation, generation

**Modern landscape**:
- Transformers dominant in NLP
- RNNs still valuable for specific applications
- Hybrid approaches combining both
