# Graph Fusion R1: Reinforcement Learning for Optimal Graph Optimization in Deep Learning Compilers

## 1. Introduction
- **Problem Statement**: Existing deep learning compilers (like `torch.compile`) rely heavily on rule-based pattern matching and greedy heuristics for graph fusion. These methods often fall into local optima and fail to exploit complex, non-obvious fusion opportunities.
- **The R1 Paradigm**: Inspired by DeepSeek-R1 and Compiler-R1, we propose a reinforcement learning approach to automate and optimize the graph fusion process.
- **Core Objective**: Minimize kernel size, optimize memory access patterns, and achieve near-optimal execution speed across diverse architectures.

## 2. Key Contributions
- **Video/Compiler-R1 Hybrid Strategy**: Combining the cold-start SFT approach from Compiler-R1 with the temporal/structural awareness needed for graph-level reasoning.
- **GraphFusion-CoT-Dataset**: A novel, high-quality reasoning dataset for "Cold Start" SFT, capturing the reasoning behind subgraph merging and equivalent replacements.
- **T-GRPO for Graph Logic**: An adaptation of the GRPO algorithm specifically designed for graph-level reasoning, using custom rewards for fusion efficiency and memory footprint.

## 3. System Architecture: The "R1 for Inductor" Stack
- **Graph Capture**: Utilizing `torchdynamo` to obtain the FX Graph.
- **Agentic Optimization (The R1 Loop)**:
    - **Observation**: Graph structure (DAG), operator types, tensor shapes, and memory layouts.
    - **Action Space**:
    - `fuse(u, v)`: Merges two adjacent nodes into a single fusion group.
    - `reorder(path)`: Optimizes the execution order of independent subgraphs to maximize cache locality.
    - `replace(subgraph, pattern_id)`: Replaces a standard subgraph with a high-performance variant (e.g., FlashAttention).
    - `split(u)`: Breaks a large fusion group to avoid register spilling.
- **Generic Hardware Spec (GHS)**: Instead of specific model names, the model receives hardware capacity tokens:
    - `Peak_FLOPS`: Theoretical compute throughput.
    - `Mem_BW`: Memory bandwidth (GB/s).
    - `L1_L2_Cache`: Cache hierarchy sizes per SM/Compute Engine.
    - `Max_Reg_Count`: Register file capacity (critical for fusion decisions).
- **Agent Model**: A reasoning-tuned LLM (e.g., Qwen-2.5-VL or similar) that generates CoT for each optimization step.
- **Lowering**: Passing the optimized graph to `torchinductor` and `triton` for kernel generation.

## 4. Training Methodology
### 4.1 Cold Start SFT: The "Reasoning" Behind Fusion
- **Data Generation**: 
    1. **Trace Expert Heuristics**: Instrument `torchinductor` to log decision-making criteria (e.g., "Memory read-to-computation ratio is low").
    2. **Optimization Search**: Use exhaustive search or MCTS on small subgraphs (up to 20 nodes) to find the absolute minimum latency.
- **CoT Annotation Schema**:
    - **Step 1: Structural Analysis**: "Analyzing the DAG, node `add_1` and `mul_1` share the same input tensor `x` and can be computed in a single sweep."
    - **Step 2: Memory Constraint Check**: "Calculating register pressure. Total tensors involved: 3. Capacity: 256. Fusion is safe."
    - **Step 3: Performance Projection**: "Merging `add_1` and `mul_1` eliminates 1 global memory store and 1 load, projected speedup: 1.2x."

### 4.2 Reinforcement Learning (RL)
- **Reward Signal**: [需要修改]
    - **Primary**: Measured kernel latency on target hardware.
    - **Efficiency Reward**: `1.0 / (Execution_Time * Compilation_Time^k)` (where `k` balances performance vs. compile speed).
    - **Secondary**: Memory access efficiency and register utilization balance.
- **Penalty & Constraints**: 
    - **Correctness**: Tensor hash verification (Strict penalty).
    - **Compile Overhead**: Direct penalty on compilation time exceeding a defined threshold.

## 5. Benchmarks & Datasets
### 5.1 Training Dataset: "GraphFusion-Corpus"
- **Synthetic Graphs**: Generate 50k random DAGs using common DL patterns (Conv-BN-Relu, Attention heads, MLP blocks) with varying tensor shapes.
- **Real-world Harvest**: Extract FX Graphs from popular HuggingFace models (Llama, ViT, Stable Diffusion) and standard libraries (TorchVision, TorchAudio).
- **The "Shadow Inductor"**: Run `torch.compile` with full logging to capture successful fusions as baseline reasoning steps.
- **MCTS with GHS**: Use Monte Carlo Tree Search on subgraphs, providing the model with "Generic Hardware Specs" to find the throughput-optimal fusion.
- **CoT Distillation**: Convert the MCTS-winning path into a step-by-step reasoning natural language template.

### 5.2 Evaluation Benchmarks & Metrics
- **Performance Models**: ResNet-50, BERT, Llama-7B/70B (layer-wise and end-to-end fusion).
- **Hard-to-Fuse Patterns**: Complex scatter-gather or non-contiguous memory access sequences.
- **Metrics**:
    - `Speedup-vs-Inductor`: Performance relative to `torch.compile`.
    - `Compile-Time-Overhead`: Relative increase in compilation time.
    - `Aha-Efficiency`: Percentage of cases where R1 found an optimization missed by heuristics.
    - A/B Test vs. torch.compile(mode='max-autotune'): This is the strongest baseline (it uses Triton autotuning). You must beat this, or at least match it with significantly lower compilation time (inference-only).
- **Generalization Test**: Train on Nvidia A100 specs (GHS). Test on Nvidia T4 or AMD MI250.
    - **Hypothesis**: The model should reason "T4 has low bandwidth, so I must fuse aggressively even if compute overhead increases," whereas "A100 has massive bandwidth, maybe fusion matters less than tile occupancy."
    - **If you can show this adaptive reasoning based on GHS tokens, the paper gets accepted.**


## 6. Case Study: The "Aha Moment" in Fusion
- **Scenario**: A complex sequence of `LayerNorm -> Linear -> Dropout -> Add` with a large hidden dimension.
- **Expert Heuristic**: Typically fuses `Linear+Dropout` but often leaves `LayerNorm` and `Add` separate due to global synchronization boundaries.
- **R1 Discovery**:
    - **Reasoning**: "Wait, if I reorder the `Add` to before the `Dropout` (mathematically equivalent in this context), I can fuse it into the `Linear`'s epilogue, saving one full round-trip to HBM!"
    - **Validation**: Hash check passes; speedup confirmed as 1.15x.

## 6. 论文写作中的 "Aha Moment"
Vision-R1 和 DeepSeek-R1 都强调了 "Aha Moment"（顿悟时刻）。在你的 Evaluation 部分，你需要寻找并展示这样的 Case：
- Case: 专家规则（Inductor）因为某些 Heuristic（如 "Shape 不对齐"）放弃了融合。
- R1: 模型输出了 <think> Wait, if I split this tensor first, the shapes will align, allowing a fusion that saves 30% bandwidth. </think>。
- 这种 Self-Correction (自我修正) 的过程是 R1 类论文的核心卖点。

The Specific "Reasoning Trace" to Target:

```<think> I see a Reshape op between MatMul and Elementwise_Add. Standard fusion breaks here because memory layout changes. However, looking at the GHS, the L2 cache is large enough to hold the tile. If I swap the Reshape to after the Add, the math remains equivalent, but now MatMul and Add are contiguous in memory. Checking validity... dimensions match. Action: Reorder(Reshape, Add) -> Fuse(MatMul, Add) </think>```

Presentation: Use a "Before/After" visual comparison of the Roofline Model analysis for this specific kernel to prove why it was faster (e.g., "Moved from Memory-Bound to Compute-Bound").


# 额外的思考
## 3. Benchmark 与 Dataset 构建策略

### 3.1 现有 Benchmark
你需要针对 PyTorch Inductor 的生态，重点关注以下 Benchmark：
1.  **TorchBench**: PyTorch 官方的标准 Benchmark，涵盖了 HuggingFace, Timm, TorchVision 等主流模型。这是你最主要的“矿源”。
2.  **HuggingFace Models**: 直接从 `transformers` 库中提取 `FX Graph`。
3.  **TIMM (PyTorch Image Models)**: 包含大量异构的视觉模型结构。

### 3.2 如何构建 Cold Start 数据集 (SFT Data)
既然你的目标是 R1 风格的 "Reasoning"，你需要的是 **(State, Reasoning_Trace, Best_Action)** 三元组，而不仅仅是 (Input, Output)。

**构建 Pipeline 建议：**
1.  **提取子图 (Subgraph Extraction)**:
    *   不要对整个 ResNet-50 做优化，而是从 TorchBench 中通过 `torch.fx` 提取数万个不同规模的子图 (Subgraphs)。【最多20个node】
2.  **暴力搜索/MCTS (Oracle Generation)**:
    *   **方法**: 对于小规模子图，使用 MCTS 或者 暴力搜索 (Exhaustive Search) 尝试所有合法的融合策略 (Fusion Strategies)。
    *   **Cost Model**: 真实的 GPU 运行时间 (Latency) 是 Gold Standard。
3.  **推理链生成 (Reasoning Trace Generation)**:
    *   这是最难的一步。你需要把 "为什么 A 优于 B" 转化为文本。
    *   **方法**: 可以通过对比 优选策略 和 默认 Heuristic 策略 的差异来生成。
    *   *例如*: "默认策略没有融合 Node A 和 B 因为它们的 Memory Access Pattern 不连续，但是 暴力搜索发现融合后减少了 kernel launch overhead，收益大于访存损失，因此选择融合。"

### 3.3 RL 数据集 (Post-SFT)
*   **Reward**: 真实的 `cuda_event` 测得的加速比。
*   **State**: 各种 `torch.fx.Node` 的属性 (Op type, shape, dtype, memory layout)。

**State Representation: The "Context Window" Trap**
The Problem: Your "System Architecture" mentions observing the DAG, shapes, and memory layouts. A large ResNet or Transformer graph in text format (IR) will explode the context window and confuse the attention mechanism. The Fix: Hierarchical Abstraction & Local Context.

Don't feed the whole graph: Optimization decisions are usually local (window of 5-10 nodes).

Structured "Prompt Embedding": Instead of raw code, use a compact structured representation.

Example: Node(Type: Conv2d, Shape: [32, 64, 224, 224], Dependencies: [N1, N2], Arithmetic_Intensity: High, Memory_Pattern: Contiguous).

Coordinate System: Give nodes IDs that imply topological order so the LLM understands "flow" without needing a GNN.

# 关键模块审核与改进建议

## A. 数据集构建 (Data Construction) - 最具挑战性的部分
你提到了利用 MCTS/暴力搜索生成 Oracle，然后蒸馏成 CoT。这是可行的，但有一个巨大的鸿沟需要跨越：如何将 MCTS 的搜索路径转化为自然语言的 "Reasoning"？
• 问题：MCTS 只会告诉你 "Fuse A+B -> 变快了"，它不会告诉你 "为什么"（例如 "因为减少了显存读写"）。如果 SFT 数据缺乏这种逻辑推导，模型可能只是在由输入背诵输出，而非学习推理。
• 解决方案参考 Vision-R1：Vision-R1 使用了 "Modality Bridging"。你可以模仿这个流程：
    1. Input: 子图结构 + MCTS 找到的最佳融合策略。
    2. Bridge Model: 使用一个强大的通用模型（如 DeepSeek-V3 或 GPT-4o），输入提示："已知在这个子图中，融合 A 和 B 比不融合快 20%，请结合 GPU 内存带宽和寄存器压力的知识，解释为什么这样做更好。"
    3. Output: 生成高质量的合成 CoT 数据（"Analyzing the DAG... memory access pattern is..."）。
    4. Filtering: 这一步非常关键，只有当生成的解释逻辑自洽时才保留，构建你的 GraphFusion-CoT-Dataset。

## B. 状态表示 (State Representation) - Compiler-R1 的教训
你的设计提到观察 "Graph structure (DAG), operator types..."。
• 挑战：直接将整个 Graph 的文本表示（IR）喂给 LLM 会导致 Context 过长且包含大量噪音。
• Compiler-R1 的经验：Compiler-R1 实验了 Raw LLVM IR 和 Autophase Features（统计特征），发现 Autophase 特征在 Token 消耗极低的情况下效果相当甚至更好。
• 建议：不要直接喂 Raw Code。设计一套 "Graph Embedding Prompt"。例如，描述节点的类型、形状、以及关键的 计算密度（Arithmetic Intensity） 和 内存访问模式（Memory Access Pattern）。这将大幅降低 RL 训练的难度。

## C. 奖励函数设计 (Reward Engineering) - 避免 Reward Hacking
你提到了使用 "Measured kernel latency" 作为主要奖励。
• 风险：真实硬件测量的 Latency 充满噪声（波动 5-10% 很常见）。在 RL（特别是 GRPO）中，这种噪声会导致策略震荡，甚至导致模型学会利用测量误差（Reward Hacking）。
• 改进方案：
    1. 混合奖励：参考 Compiler-R1 使用指令数（Instruction Count）这种确定性指标。对于图层融合，你可以引入 "理论算术强度" 或 "内存搬运量 (Global Memory Traffic)" 作为确定性的辅助奖励。
    2. Penalty 设计：Agent-R1 强调了 Action Mask 和 Format Reward。如果模型输出了非法的融合（例如导致环路），不仅要给负奖励，更要在推理阶段就 Mask 掉这些 Logits，或者在 RL 训练中给予极大的惩罚（如 -1.0），并在 SFT 阶段就教会模型进行拓扑合法性检查。

## D. 强化学习算法 (RL Algorithm)
你提到了 "T-GRPO"。
• 建议：直接使用 GRPO 是明智的，因为它不需要 Critic 模型，显存开销小。
• 创新点包装：你的 "T-GRPO" 可以具体化为 "Topologically-Constrained GRPO"。即在采样 Group 时，强制所有采样的 Action 序列必须通过拓扑合法性检查。如果一个 Sample 非法，直接在 Group 内部将其 Advantage 设为最低，迫使模型学习图的结构约束。


# 代码实现建议
pytorch/torch/_inductor/fx_passes 主要是包含优化图的 Pass（Optimization Passes），但并不完全是。确切地说，它包含了一系列用于 Graph IR 转换的工具和逻辑，其中绝大多数是为了通过图融合、量化、内存优化等手段来提升性能，但也有一些文件属于基础设施、辅助工具或流程管理代码。

具体来说，该目录下的文件可以大致分为以下几类：

1. 真正的优化 Pass (Optimization Passes) 这是该目录即其核心内容，绝大多数文件都是此类。主要包括：
    * 算子融合 (Fusion): 如 fuse_attention.py (注意力机制融合), b2b_gemm.py (矩阵乘法融合), mkldnn_fusion.py, group_batch_fusion.py 等。
    * 量化与降精度 (Quantization): 如 quantization.py。
    * 内存优化: 如 pad_mm.py (Padding), split_cat.py (拆分/拼接优化), reinplace.py (重新引入 inplace 操作以减少内存拷贝)。
    * 专用模式匹配: 如 serialized_patterns/ 目录下的模式。
2. Pass 管理与编排 (Pass Managers/Orchestration) 包含定义 Pass 执行顺序和逻辑的入口文件：
    * 【非常重要】post_grad.py: 定义了在梯度计算之后运行的一系列 Pass（Inductor 的主要优化阶段）。
    * pre_grad.py: 定义了在梯度计算之前运行的 Pass（通常用于训练场景）。
    * 这些文件本身不一定是具体的优化算法，而是负责调度其他 Pass 的“容器”。
3. 图变换与 Lowering (Lowering/Decomposition) 有些 Pass 更多是为了将算子转换为后端支持的形式或进行标准化，虽然也是图变换，但目的是正确性或对接而非单纯优化：
    * decompose_mem_bound_mm.py: 分解某些内存受限的矩阵乘法。
    * decompose_scan_to_while_loop.py: 将 scan 算子降级为 while loop。
4. 基础设施与辅助工具 (Infrastructure & Utilities) 包含非 Pass 的辅助代码：
    * graph_view.py: 用于查看和组织 FX Graph 的辅助类，并非变换 Pass。
    * numeric_utils.py: 数值相关的辅助函数。
    * memory_estimator.py: 内存估算工具，用于辅助决策。
    * README.md: 文档说明（明确提到了编写 Pass 的一些不变量规定）。

总结： 虽然该目录的核心目的是图层面的优化，但它是 Inductor FX Pass 及其相关生态的集合地，因此也包含了很多非 Pass 的辅助代码和Pass 管理代码。如果你在寻找 Inductor 的核心图优化逻辑，这里确实是正确的地方。

## post_grad.py

```
graph TD
    A[Start: post_grad_passes] --> B[Cleanup: DCE, FSDP, Profiler]
    B --> C[Pattern Matching & Fusion: GroupBatch, General Patterns, Split/Cat, GEMM]
    C --> D[Distributed: TP, DDP, Bucketing, Overlap]
    D --> E[Finalization: Stable Sort, Custom Backends]
    E --> F[Mutation: Reinplace Ops, Decompositions]
    F --> G[End]
```

### 核心模式匹配与融合 (Pattern Matching & Fusions)
这部分是优化的重头戏，依赖 config.pattern_matcher 开关：

- Group Batch Fusion: group_batch_fusion_passes，对某些算子进行批处理融合。
- No-op/Assert Removal: 移除无用算子和断言。
- Custom Pre-Pass: 执行用户自定义的 pre-pass (post_grad_custom_pre_pass)。
- 【非常重要】General Patterns (pass_patterns): 分三阶段执行通用的图模式匹配优化：
    - pass_patterns 是一个包含 3 个 PatternMatcherPass 的列表，按顺序执行。
    - 包含了诸如 
    prepare_softmax_pattern
    (Softmax 优化) 等通用替换规则。
- 【非常重要】Post Grad Fusions (POST_GRAD_PATTERNS):
    - 根据 config.post_grad_fusion_options 遍历配置的融合 Pass。
    - 主要包含 split_cat (拆分/拼接融合) 等。
- 特殊融合:
    - B2B_GEMM_PASS: Back-to-Back GEMM 融合 (如果开启)。
    - mkldnn_fusion: 如果是 CPU/MKLDNN 环境，执行 grouped_gemm_pass 和 concat_linear_woq_int4。


### 代码修改切入点
1. pass_patterns = 通用战术库 (General Tactics)
    - 代码现状：在 post_grad.py 中，pass_patterns 是一个包含 3 个 PatternMatcherPass 的列表，按顺序执行。它不仅包含 prepare_softmax_pattern，还是 register_replacement 的默认容器。
    - R1 结合点：
        - Action Space (Replace)：当 Agent 输出 Action: Replace(Subgraph A, Subgraph B) 时，本质上就是在动态生成一条 Pattern Match 规则。
        - 实现路径：你的 Agent 不必真的去修改 post_grad.py 源码，而是可以在运行时构建临时的 PatternMatcherPass，将 Agent 发现的 "高价值替换" (Aha Moment) 注册进去并立即执行。
        - 案例：Agent 发现 LayerNorm -> Linear 可以融合，于是生成一个 Pattern 对象塞入 pass_patterns 执行。
2. POST_GRAD_PATTERNS = 特种武器库 (Specialized Weapons)
    - 代码现状：这是一个字典（Dict[str, PatternMatcherPass]），包含像 split_cat（拆分/拼接融合）、pad_mm（矩阵乘法 Padding）等重型优化。这些 Pass 通常逻辑复杂，而且是否开启往往取决于 Config (config.post_grad_fusion_options)。
    - R1 结合点：
        - Action Space (Enable/Disable/Order)：这完全对应 Agent 的决策。
        - 决策粒度：目前的 Inductor 是全图应用这些 Pass（一开全开）。R1 Agent 可以做到子图级应用——"对于这个特定的 Concat 节点，开启 split_cat 优化；但对于另一个，因为显存带宽限制，保持原样"。
        - 实现路径：Agent 可以调用 POST_GRAD_PATTERNS['split_cat'].apply(graph)，甚至更细粒度地只对特定 Node 集合运行。
3. 未被提及的第三个切入点：PatternMatcherPass 本身
    - 深层结合：PatternMatcherPass 目前是基于贪婪匹配 (Greedy Matching) 的。
    - R1 核心机会：如果你的 R1 Agent 足够强，它可以直接接管 PatternMatcherPass.apply 内部的逻辑。
        - 现在的逻辑：找到一个 Match -> 立即替换。

## scheduler.py
### 3. 融合类型

#### 垂直融合 (Vertical Fusion)

**Producer-Consumer 关系：**

```python
# 融合前:
node1 (producer): buf1 = x + 1      # 写入中间缓冲区 buf1
node2 (consumer): buf2 = buf1 * 2   # 读取 buf1

# 融合后:
fused_kernel:
    buf2 = (x + 1) * 2  # 省去 buf1 的中间存储，减少内存访问
```

#### 水平融合 (Horizontal Fusion)

**独立操作共享输入：**

```python
# 融合前:
node1: buf1 = input * 2     # 加载 input
node2: buf2 = input + 1     # 再次加载 input

# 融合后:
fused_kernel:
    tmp = load(input)       # 只加载一次
    buf1 = tmp * 2
    buf2 = tmp + 1
```

**收益：** 共享输入加载，减少全局内存访问

### 4. 融合评分机制 (`score_fusion_memory`, 5607行)

用于量化融合的收益，基于**共享内存访问量**：

    """
    计算融合后能节省的内存访问量（字节数）

    评分越高 → 融合收益越大 → 更倾向融合
    """

**评分阈值** (`config.score_fusion_memory_threshold`):
- 默认值通常为 1 (即任何正收益都融合)
- 可通过配置调整融合激进程度

### 5. 特殊融合：混合顺序规约 (`MixOrderReduction`, 135行)

#### 问题场景

```python
# 例如：同一 tensor 的不同维度规约
tensor.shape = (M, N)

node1: reduce(tensor, dim=0)  # 行规约: (M, N) → (N,)
node2: reduce(tensor, dim=1)  # 列规约: (M, N) → (M,)

# 传统方法：两次遍历 tensor
# - 第一次按列遍历
# - 第二次按行遍历
```

#### 优化思路

**MixOrderReduction** 可以一次遍历完成两种规约：

```python
# 融合后的 kernel:
for i in range(M):
    for j in range(N):
        value = tensor[i, j]
        row_result[i] += value    # 列规约
        col_result[j] += value    # 行规约
```

### 6. 依赖管理 (`dependencies`)

#### 依赖类型

```python
from .dependencies import Dep, MemoryDep, StarDep, WeakDep

# 1. MemoryDep - 内存依赖（特定索引）
MemoryDep(name='buf0', index=x0 + 1)  # 读取 buf0[x0 + 1]

# 2. StarDep - 全依赖（任意位置）
StarDep(name='buf0')  # 读取 buf0 的所有位置

# 3. WeakDep - 弱依赖（用于 mutation）
WeakDep(name='buf0')  # 仅用于排序，不影响正确性
```


### 7. SFT数据
scheduler.py中包含了不能融合why的解释，

### 8. 最佳集成点：InductorChoices (The Golden Key)

经过深度代码分析，我们发现了 Inductor 预留的官方扩展接口：`torch._inductor.choices.InductorChoices`。

**为什么这是最佳 Action Space：**
`scheduler.py` 中的 `can_fuse` 和 `score_fusion_memory` 实际上代理给了 `V.choices` (即 `InductorChoices` 的实例)。
PyTorch 允许通过 `config.inductor_choices_class` 替换这个类。

**集成策略 (Action Implementation)：**
1.  **不修改** `scheduler.py` 的复杂逻辑。
2.  **继承** `InductorChoices` 创建 `RLInductorChoices`。
3.  **重写** `score_fusion` 方法：
    - 原逻辑：计算内存收益 (Heuristic)。
    - **R1 逻辑**：查询 Agent 的决策 (Policy)。
    ```python
    def score_fusion(self, node1, node2):
        # 1. 检查 Agent 是否有关于这两个节点的指令
        agent_score = self.agent_policy.get(node1.name, node2.name)
        if agent_score is not None:
            return agent_score
        
        # 2. 如果没有指令，回退到默认启发式
        return super().score_fusion(node1, node2)
    ```

**结论：**
GraphFusionR1 不需要在大模型里重写编译器的 C++/Python 逻辑。R1 Agent 只需要作为 **High-Level Planner**，输出的一系列 Fusion Action 最终转化为 `RLInductorChoices` 内部的评分表即可。这完美符合 Compiler-R1 的 "Tool Calling" 范式。

fuse(node1, node2)
split(node)
swap(node1, node2)