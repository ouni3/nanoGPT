# nanoGPT 架构详解 (Architecture Details)

本文档详细解释了 nanoGPT (即 GPT-2) 的模型架构与数据流转过程。

## 1. 整体架构流程图

下面的 Mermaid 图展示了数据如何从输入的 Token 索引流向最终的概率分布输出。

```mermaid
graph TD
    subgraph Input Processing
        Input["输入 Token 索引<br/>(Batch, Sequence Length)"] --> TokEmb["Token Embedding<br/>(wte)"]
        Input --> PosIdx["生成位置索引<br/>0, 1, ..., T-1"]
        PosIdx --> PosEmb["Positional Embedding<br/>(wpe)"]
        TokEmb --> Add["相加: Token + Pos"]
        PosEmb --> Add
        Add --> Dropout1["Dropout"]
    end

    subgraph Transformer Body
        Dropout1 --> Block1["Transformer Block 1"]
        Block1 --> Block2["Transformer Block 2"]
        Block2 --> BlockDots["..."]
        BlockDots --> BlockN["Transformer Block N"]
    end

    subgraph Output Head
        BlockN --> LayerNormF["LayerNorm Final"]
        LayerNormF --> LinearHead["Linear Head<br/>(Un-embedding)"]
        LinearHead --> Logits["Logits<br/>(Batch, Seq, Vocab)"]
        Logits --> Softmax["Softmax"]
        Softmax --> Probs["输出概率分布"]
    end

    style Input fill:#f9f,stroke:#333,stroke-width:2px
    style Probs fill:#9f9,stroke:#333,stroke-width:2px
```

## 2. 核心组件解析

### 2.1 Embedding Layer (嵌入层)
GPT 是一个纯 Decoder 架构，它没有 Encoder。
*   **Token Embedding (`wte`)**: 将离散的整数 token ID 映射为连续的向量。维度为 `(vocab_size, n_embd)`。
*   **Positional Embedding (`wpe`)**: 由于 Transformer 本身不具备处理序列顺序的能力，我们需要显式地加入位置信息。GPT 使用可学习的位置编码，维度为 `(block_size, n_embd)`。
*   **融合**: 两者直接相加 `x = tok_emb + pos_emb`。

### 2.2 Transformer Block (解码器层)
这是模型的主体，由多个堆叠的 Block 组成。每个 Block 包含两个主要子层：
1.  **Causal Self-Attention (因果自注意力)**: 处理 Token 之间的关系。
2.  **MLP (多层感知机)**: 对每个 Token 的特征进行独立处理和非线性变换。

每个子层通过 **LayerNorm (层归一化)** 和 **Residual Connection (残差连接)** 连接，结构如下：
`x = x + attn(ln1(x))`
`x = x + mlp(ln2(x))`
*注意：GPT-2 采用 "Pre-LayerNorm" 结构，即先做 Norm 再进入 Attention/MLP。*

### 2.3 Self-Attention 机制详解

Self-Attention 是 Transformer 的灵魂。它的核心是计算 Query (Q), Key (K), Value (V) 的交互。

```mermaid
graph LR
    Input(输入 X) --> Linear[Linear Projection]
    Linear --> Split{Split Heads}
    Split --> Q(Q: Query)
    Split --> K(K: Key)
    Split --> V(V: Value)
    
    Q --> MatMul1((MatMul<br/>Q @ K_T))
    K --> MatMul1
    
    MatMul1 --> Scale[Scale<br/>1/sqrt d_k]
    Scale --> Mask[Causal Mask<br/>屏蔽未来信息]
    Mask --> Softmax[Softmax]
    Softmax --> Dropout[Dropout]
    
    Dropout --> MatMul2((MatMul<br/>Attn @ V))
    V --> MatMul2
    
    MatMul2 --> Concat[Concat Heads]
    Concat --> Output(输出 Y)

    style Mask fill:#ff9,stroke:#333
```

#### 关键步骤说明：
1.  **Q, K, V**: 全部源自同一个输入 `x`（所以叫 **Self**-Attention）。
    *   **Query**: 我想查什么？
    *   **Key**: 我包含什么信息？
    *   **Value**: 如果匹配上了，我提供什么内容？
2.  **Scaled Dot-Product (缩放点积)**: `Score = Q @ K.T / sqrt(dim)`。点积越大，表示相关性越高。除以根号维度是为了防止数值过大导致 Softmax 梯度消失。
3.  **Causal Mask (因果掩码)**: **这是 GPT (生成式模型) 与 BERT 的核心区别**。
    *   在预测第 `t` 个词时，模型只能看到 `0` 到 `t` 的词，绝不能看到 `t+1` 及以后的词。
    *   实现上，我们将 Attention 矩阵的右上三角全部设为负无穷 (`-inf`)，Softmax 后变为 0。
4.  **Softmax**: 将得分归一化为概率，总和为 1。
5.  **Output**: `Output = Softmax(Score) @ V`。即根据注意力权重对 Value 进行加权求和。

### 2.4 MLP (Feed Forward)
*   这是一个简单的两层全连接网络，作用于每个 Token 位置（Position-wise）。
*   流程: `Input -> Linear(4*embd) -> GELU -> Linear(embd) -> Output`。
*   它将维度临时放大 4 倍，增加模型的非线性拟合能力。

## 3. 输出层
经过 `N` 层 Transformer Block 后，得到最终的特征向量。
1.  **LayerNorm**: 最后的归一化。
2.  **Linear Head**: 将维度从 `n_embd` 映射回 `vocab_size`。
3.  **Softmax**: 得到下一个 Token 的概率分布。

在训练时，我们使用 **Cross Entropy Loss** 计算预测概率与真实下一个 Token 的差异。
在推理时，我们根据这个概率分布进行采样（Sampling），选出下一个词，并将其加入输入序列，循环往复。