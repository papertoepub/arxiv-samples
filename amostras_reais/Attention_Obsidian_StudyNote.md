---
title: "Attention Is All You Need"
authors:
  - "Ashish Vaswani"
  - "Noam Shazeer"
  - "Niki Parmar"
  - "Jakob Uszkoreit"
  - "et al."
source: "arXiv:1706.03762 · PaperToEPUB Sample"
language: "en"
date_converted: 2026-12-28
tags:
  - academic-paper
  - study-pack
---

# Attention Is All You Need

## 0. Study Guide (Executive Summary & Glossary)

### Executive Summary

The paper introduces the Transformer, a novel neural network architecture designed for sequence transduction tasks such as machine translation, which relies entirely on attention mechanisms while completely dispensing with recurrence and convolutions. Traditional sequence models depend on recurrent neural networks (RNNs) or convolutional neural networks (CNNs), which process sequences sequentially or require a growing number of operations for distant positions, severely limiting parallelization during training. In contrast, the Transformer connects encoder and decoder stacks solely via multi-head self-attention, allowing global dependencies between any two positions to be computed in a constant number of operations.

At the core of the Transformer architecture are scaled dot-product attention and multi-head attention mechanisms. Scaled dot-product attention computes compatibility scores between queries, keys, and values, scaling the dot products by the inverse square root of the key dimension to prevent vanishing gradients in the softmax function under high-dimensional settings. Multi-head attention extends this by projecting queries, keys, and values into multiple representation subspaces, enabling the model to jointly attend to information from different positions simultaneously. Each encoder and decoder layer also incorporates position-wise fully connected feed-forward networks, residual connections, and layer normalization.

Experimental results demonstrate that the Transformer achieves superior translation quality while requiring significantly less computation time to train. It established new state-of-the-art BLEU scores on the WMT 2014 English-to-German and English-to-French translation tasks while fractionally reducing training costs compared to existing literature. Furthermore, the architecture generalizes effectively to other tasks, such as English constituency parsing, proving its versatility and robustness as a foundational framework in natural language processing.

### Key Takeaways

- The Transformer architecture entirely eliminates recurrence and convolutions, relying solely on attention mechanisms to model global dependencies between input and output sequences.
- Eliminating sequential recurrent computations drastically improves parallelization capabilities, enabling significantly faster training times on modern hardware accelerators.
- Scaled dot-product attention divides query-key dot products by $\sqrt{d_k}$ to prevent pushing the softmax function into regions with extremely small gradients when $d_k$ is large.
- Multi-head attention projects queries, keys, and values into multiple subspaces, allowing the model to jointly attend to information from different positions and representation subspaces.
- The decoder uses masked self-attention to prevent leftward information flow, preserving the auto-regressive property so that predictions at position $i$ rely only on prior outputs.
- Residual connections followed by layer normalization are applied around every sub-layer in both encoder and decoder stacks to facilitate gradient flow and stabilization.
- Position-wise feed-forward networks consist of two linear transformations with a ReLU activation in between, operating identically and separately on each sequence position.

### Glossary of Terms & Symbols

| Term / Symbol | Meaning |
| :--- | :--- |
| Transformer | A sequence transduction model architecture based entirely on attention mechanisms, eschewing recurrence and convolutions completely. |
| Self-Attention | An attention mechanism relating different positions of a single sequence to compute a representation of that sequence. |
| Scaled Dot-Product Attention | An attention function where query-key dot products are scaled by $\frac{1}{\sqrt{d_k}}$ before applying a softmax function over values. |
| Multi-Head Attention | An extension of attention that runs several attention layers in parallel using learned linear projections of queries, keys, and values. |
| Auto-regressive | A property where a model generates output symbols one element at a time, consuming previously generated symbols as additional input. |
| Encoder-Decoder Architecture | A standard neural network structure where an encoder maps an input sequence to continuous representations, and a decoder generates an output sequence auto-regressively. |
| Position-wise Feed-Forward Network | A fully connected feed-forward network applied separately and identically to each position in the sequence, consisting of two linear transformations and a ReLU. |
| Layer Normalization | A normalization technique applied after each sub-layer (combined with residual connections) to stabilize training dynamics. |
| Masked Attention | A modification in the decoder's self-attention sub-layer that sets illegal future connections to $-\infty$ to prevent leftward information flow. |
| BLEU | Bilingual Evaluation Understudy, an algorithmic metric used for evaluating the quality of machine-translated text against reference translations. |

### Key Equations Explained

#### Scaled Dot-Product Attention

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

> Computes attention weights by taking the matrix dot product of queries $Q$ and transposed keys $K^T$, scaling by the square root of key dimension $d_k$, applying a softmax function, and multiplying by values $V$.

#### Multi-Head Attention

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, ..., \text{head}_h)W^O$$

> Combines outputs from multiple parallel attention heads via concatenation and a final learned linear projection matrix $W^O$.

#### Position-wise Feed-Forward Network

$$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$

> Applies two linear transformations with an intermediate ReLU activation function to each sequence position independently.

---

## Flashcards (Q&A / Spaced Repetition)

**Q1 (architecture):** What is the primary structural difference between the Transformer architecture and traditional sequence transduction models?
**A1:** The Transformer dispenses with recurrence and convolutions entirely, relying solely on attention mechanisms to compute global dependencies.

**Q2 (mechanism):** Why does Scaled Dot-Product Attention divide query-key dot products by $\sqrt{d_k}$?
**A2:** To counteract extremely small gradients in the softmax function caused by large magnitude dot products when $d_k$ is large.

**Q3 (formula):** What is the mathematical formulation of Scaled Dot-Product Attention using matrices $Q$, $K$, $V$, and key dimension $d_k$?
**A3:** $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

**Q4 (mechanism):** How does Multi-Head Attention prevent a single attention head from averaging out diverse representational information?
**A4:** It projects queries, keys, and values into $h$ different learned linear subspaces, executes parallel attention heads, concatenates their outputs, and projects them again.

**Q5 (architecture):** How does the Transformer decoder maintain the auto-regressive property during training and inference?
**A5:** It applies a mask inside the scaled dot-product attention sub-layer to set illegal future connections to $-\infty$ before the softmax.

**Q6 (architecture):** What exact sub-layer components are wrapped around each encoder and decoder sub-layer in the Transformer to facilitate gradient flow?
**A6:** A residual connection around the sub-layer followed immediately by layer normalization: $\text{LayerNorm}(x + \text{Sublayer}(x))$.

**Q7 (formula):** What are the inner structure and operations of the Position-wise Feed-Forward Networks (FFN) in the Transformer layers?
**A7:** Two linear transformations with a ReLU activation function in between, applied separately and identically to each position: $$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$

---

# Full Text

## Abstract

The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. The best performing models also connect the encoder and decoder through an attention mechanism. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train. Our model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task, improving over the existing best results, including ensembles, by over 2 BLEU. On the WMT 2014 English-to-French translation task, our model establishes a new single-model state-of-the-art BLEU score of 41.8 after training for 3.5 days on eight GPUs, a small fraction of the training costs of the best models from the literature. We show that the Transformer generalizes well to other tasks by applying it successfully to English constituency parsing both with large and limited training data.

## 1. Introduction

Recurrent neural networks, long short-term memory [13] and gated recurrent [7] neural networks in particular, have been firmly established as state of the art approaches in sequence modeling and transduction problems such as language modeling and machine translation [35, 2, 5]. Numerous efforts have since continued to push the boundaries of recurrent language models and encoder-decoder architectures [38, 24, 15].

Recurrent models typically factor computation along the symbol positions of the input and output sequences. Aligning the positions to steps in computation time, they generate a sequence of hidden states $h_t$, as a function of the previous hidden state $h_{t-1}$ and the input for position $t$. This inherently sequential nature precludes parallelization within training examples, which becomes critical at longer sequence lengths, as memory constraints limit batching across examples. Recent work has achieved significant improvements in computational efficiency through factorization tricks [21] and conditional computation [32], while also improving model performance in case of the latter. The fundamental constraint of sequential computation, however, remains.

Attention mechanisms have become an integral part of compelling sequence modeling and transduction models in various tasks, allowing modeling of dependencies without regard to their distance in the input or output sequences [2, 19]. In all but a few cases [27], however, such attention mechanisms are used in conjunction with a recurrent network.

In this work we propose the Transformer, a model architecture eschewing recurrence and instead relying entirely on an attention mechanism to draw global dependencies between input and output. The Transformer allows for significantly more parallelization and can reach a new state of the art in translation quality after being trained for as little as twelve hours on eight P100 GPUs.

## 2. Background

The goal of reducing sequential computation also forms the foundation of the Extended Neural GPU [16], ByteNet [18] and ConvS2S [9], all of which use convolutional neural networks as basic building block, computing hidden representations in parallel for all input and output positions. In these models, the number of operations required to relate signals from two arbitrary input or output positions grows in the distance between positions, linearly for ConvS2S and logarithmically for ByteNet. This makes it more difficult to learn dependencies between distant positions [12]. In the Transformer this is reduced to a constant number of operations, albeit at the cost of reduced effective resolution due to averaging attention-weighted positions, an effect we counteract with Multi-Head Attention as described in section 3.2.

Self-attention, sometimes called intra-attention is an attention mechanism relating different positions of a single sequence in order to compute a representation of the sequence. Self-attention has been used successfully in a variety of tasks including reading comprehension, abstractive summarization, textual entailment and learning task-independent sentence representations [4, 27, 28, 22].

End-to-end memory networks are based on a recurrent attention mechanism instead of sequence-aligned recurrence and have been shown to perform well on simple-language question answering and language modeling tasks [34].

To the best of our knowledge, however, the Transformer is the first transduction model relying entirely on self-attention to compute representations of its input and output without using sequence-aligned RNNs or convolution. In the following sections, we will describe the Transformer, motivate self-attention and discuss its advantages over models such as [17, 18] and [9].

## 3. Model Architecture

Most competitive neural sequence transduction models have an encoder-decoder structure [5, 2, 35]. Here, the encoder maps an input sequence of symbol representations $(x_1, ..., x_n)$ to a sequence of continuous representations $\mathbf{z} = (z_1, ..., z_n)$. Given $\mathbf{z}$, the decoder then generates an output sequence $(y_1, ..., y_m)$ of symbols one element at a time. At each step the model is auto-regressive [10], consuming the previously generated symbols as additional input when generating the next.

> **[Figure (fig1 — p. 3)]:** Figure 1: The Transformer - model architecture.

The Transformer follows this overall architecture using stacked self-attention and point-wise, fully connected layers for both the encoder and decoder, shown in the left and right halves of Figure 1, respectively.

### 3.1 Encoder and Decoder Stacks

**Encoder:** The encoder is composed of a stack of $N = 6$ identical layers. Each layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, position-wise fully connected feed-forward network. We employ a residual connection [11] around each of the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is $\text{LayerNorm}(x + \text{Sublayer}(x))$, where $\text{Sublayer}(x)$ is the function implemented by the sub-layer itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of dimension $d_{\text{model}} = 512$.

**Decoder:** The decoder is also composed of a stack of $N = 6$ identical layers. In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack. Similar to the encoder, we employ residual connections around each of the sub-layers, followed by layer normalization. We also modify the self-attention sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for position $i$ can depend only on the known outputs at positions less than $i$.

### 3.2 Attention

An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is computed as a weighted sum of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key.

> **[Figure (fig2 — p. 4)]:** Figure 2: (left) Scaled Dot-Product Attention. (right) Multi-Head Attention consists of several attention layers running in parallel.

#### 3.2.1 Scaled Dot-Product Attention

We call our particular attention "Scaled Dot-Product Attention" (Figure 2). The input consists of queries and keys of dimension $d_k$, and values of dimension $d_v$. We compute the dot products of the query with all keys, divide each by $\sqrt{d_k}$, and apply a softmax function to obtain the weights on the values.

In practice, we compute the attention function on a set of queries simultaneously, packed together into a matrix $Q$. The keys and values are also packed together into matrices $K$ and $V$. We compute the matrix of outputs as:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V \tag{1}$$

The two most commonly used attention functions are additive attention [2], and dot-product (multiplicative) attention. Dot-product attention is identical to our algorithm, except for the scaling factor of $\frac{1}{\sqrt{d_k}}$. Additive attention computes the compatibility function using a feed-forward network with a single hidden layer. While the two are similar in theoretical complexity, dot-product attention is much faster and more space-efficient in practice, since it can be implemented using highly optimized matrix multiplication code.

While for small values of $d_k$ the two mechanisms perform similarly, additive attention outperforms dot product attention without scaling for larger values of $d_k$ [3]. We suspect that for large values of $d_k$, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients^[4]. To counteract this effect, we scale the dot products by $\frac{1}{\sqrt{d_k}}$.

#### 3.2.2 Multi-Head Attention

Instead of performing a single attention function with $d_{\text{model}}$-dimensional keys, values and queries, we found it beneficial to linearly project the queries, keys and values $h$ times with different, learned linear projections to $d_k$, $d_k$ and $d_v$ dimensions, respectively. On each of these projected versions of queries, keys and values we then perform the attention function in parallel, yielding $d_v$-dimensional output values. These are concatenated and once again projected, resulting in the final values, as depicted in Figure 2.

Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this.

$$\begin{aligned}
\text{MultiHead}(Q, K, V) &= \text{Concat}(\text{head}_1, ..., \text{head}_h)W^O \\
\text{where } \text{head}_i &= \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)
\end{aligned}$$

Where the projections are parameter matrices $W_i^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$ and $W^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}$.

In this work we employ $h = 8$ parallel attention layers, or heads. For each of these we use $d_k = d_v = d_{\text{model}}/h = 64$. Due to the reduced dimension of each head, the total computational cost is similar to that of single-head attention with full dimensionality.

#### 3.2.3 Applications of Attention in our Model

The Transformer uses multi-head attention in three different ways:
- In "encoder-decoder attention" layers, the queries come from the previous decoder layer, and the memory keys and values come from the output of the encoder. This allows every position in the decoder to attend over all positions in the input sequence. This mimics the typical encoder-decoder attention mechanisms in sequence-to-sequence models such as [38, 2, 9].
- The encoder contains self-attention layers. In a self-attention layer all of the keys, values and queries come from the same place, in this case, the output of the previous layer in the encoder. Each position in the encoder can attend to all positions in the previous layer of the encoder.
- Similarly, self-attention layers in the decoder allow each position in the decoder to attend to all positions in the decoder up to and including that position. We need to prevent leftward information flow in the decoder to preserve the auto-regressive property. We implement this inside of scaled dot-product attention by masking out (setting to $-\infty$) all values in the input of the softmax which correspond to illegal connections. See Figure 2.

### 3.3 Position-wise Feed-Forward Networks

In addition to attention sub-layers, each of the layers in our encoder and decoder contains a fully connected feed-forward network, which is applied to each position separately and identically. This consists of two linear transformations with a ReLU activation in between.

$$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2 \tag{2}$$

While the linear transformations are the same across different positions, they use different parameters from layer to layer. Another way of describing this is as two convolutions with kernel size $1$. The dimensionality of input and output is $d_{\text{model}} = 512$, and the inner-layer has dimensionality $d_{ff} = 2048$.

### 3.4 Embeddings and Softmax

Similarly to other sequence transduction models, we use learned embeddings to convert the input tokens and output tokens to vectors of dimension $d_{\text{model}}$. We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities. In our model, we share the same weight matrix between the two embedding layers and the pre-softmax linear transformation, similar to [30]. In the embedding layers, we multiply those weights by $\sqrt{d_{\text{model}}}$.

---

*[4] To illustrate why the dot products get large, assume that the components of $q$ and $k$ are independent random variables with mean $0$ and variance $1$. Then their dot product, $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$, has mean $0$ and variance $d_k$.*
