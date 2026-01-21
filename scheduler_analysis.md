# PyTorch Inductor Scheduler 架构分析

> 文件位置: `pytorch/torch/_inductor/scheduler.py`
> 总行数: **6969 行**
> 作用: Inductor 编译器的核心调度器，负责图优化和操作融合

---

## 📋 核心架构概览

`scheduler.py` 是 PyTorch Inductor 后端的调度核心，负责将 FX Graph 的 IR 节点进行优化、融合和调度。

### 主要类层次结构

```
Scheduler (调度器主类)
├── BaseSchedulerNode (节点基类)
│   ├── SchedulerNode (计算节点)
│   ├── ExternKernelSchedulerNode (外部内核节点)
│   ├── NopKernelSchedulerNode (空操作节点)
│   ├── FusedSchedulerNode (融合节点)
│   │   ├── FusedMixOrderReductions (混合顺序规约融合)
│   │   └── ForeachKernelSchedulerNode (Foreach 内核)
│   └── GroupedSchedulerNode (分组节点)
└── SchedulerBuffer (缓冲区管理)
```

### 核心类列表

| 类名 | 行数 | 作用 |
|------|------|------|
| `FusionResult` | 103 | 融合决策结果封装 |
| `PendingFusion` | 125 | 待处理的融合操作 |
| `MixOrderReduction` | 135 | 混合顺序规约优化工具 |
| `SchedulerBuffer` | 425 | 缓冲区管理 |
| `BaseSchedulerNode` | 537 | 调度节点基类 |
| `SchedulerNode` | 1495 | 标准计算节点 |
| `FusedSchedulerNode` | 1870 | 融合后的节点容器 |
| `Scheduler` | 2856 | **主调度器** |
| `BaseScheduling` | 6804 | 后端调度抽象基类 |

---

## 🎯 核心功能模块

### 1. Scheduler 类 (2856-6800行)

这是整个调度器的主控制器，初始化流程：

```python
class Scheduler:
    def __init__(self, nodes: list[ir.Operation]):
        # 1. 创建调度节点
        self.nodes = [self.create_scheduler_node(n) for n in nodes]

        # 2. 计算依赖关系
        self.compute_dependencies()

        # 3. 拓扑排序
        self.nodes = self.topological_sort_schedule(self.nodes)

        # 4. 死代码消除
        self.dead_node_elimination()

        # 5. 计算祖先关系
        self.compute_ancestors()

        # 6. ⭐ 节点融合 (核心优化)
        self.nodes = self.fuse_nodes(self.nodes)

        # 7. 循环合并
        self.merge_loops()

        # 8. 内存优化
        if config.reorder_for_peak_memory:
            self.nodes = reorder_for_peak_memory(...)

        # 9. 计算缓冲区最后使用
        self.compute_last_usage()
```

**关键方法:**

| 方法 | 位置 | 功能 |
|------|------|------|
| `compute_dependencies()` | 3160 | 构建节点间的读写依赖图 |
| `fuse_nodes()` | 3661 | 多轮迭代融合节点 |
| `can_fuse()` | 5283 | **判断两节点能否融合** ⭐ |
| `score_fusion_memory()` | 5607 | 计算融合的内存收益评分 |
| `can_fuse_vertical()` | 5466 | 检查垂直融合合法性 |

---

### 2. 节点融合机制 (核心算法)

#### 融合入口: `fuse_nodes()` (3661行)

```python
def fuse_nodes(self, nodes: list[BaseSchedulerNode]) -> list[BaseSchedulerNode]:
    """
    多轮迭代融合，最多10轮，直到收敛
    """
    for i in range(10):
        old_len = len(nodes)
        fusion_log.debug("===== attempting fusion (%d/10): %d nodes =====", i + 1, old_len)

        # 单次融合
        nodes = self.fuse_nodes_once(nodes, is_reorder_round=False)

        new_len = len(nodes)
        fusion_log.debug("completed fusion round (%d/10): fused %d nodes into %d nodes",
                        i + 1, old_len, new_len)

        # 收敛判断
        if new_len == old_len or new_len == 1:
            break

    # 循环重排序优化
    if config.loop_ordering_after_fusion:
        nodes = self.fuse_nodes_once(nodes, is_reorder_round=True)

    return nodes
```

#### 融合判断: `can_fuse()` (5283行)

**这是 GraphFusionR1 项目的核心修改点！**

```python
def can_fuse(
    self,
    node1: BaseSchedulerNode,
    node2: BaseSchedulerNode,
    can_reorder: bool = False,
    allow_mix_order_reduction: bool = True,
) -> bool:
    """
    判断 node1 和 node2 能否融合
    返回 True/False
    """

    # ========== 1. 基础检查 ==========
    if node1 is node2:
        return False

    why = WhyNoFuse(node1, node2)  # 调试工具，记录不融合原因

    # 检查 GroupedSchedulerNode
    if isinstance(node1, GroupedSchedulerNode) or isinstance(node2, GroupedSchedulerNode):
        why("grouped node must not be fused with other nodes")
        return False

    # 检查 ExternKernel/NopKernel
    if isinstance(node1, (ExternKernelSchedulerNode, NopKernelSchedulerNode)):
        why("node1 is extern or nop")
        return False

    # ========== 2. 依赖检查 ==========
    if node2.get_operation_names() & node1.ancestors:
        why("node1 must go before node2")
        return False

    # ========== 3. 设备检查 ==========
    device = node1.get_device()
    device2 = node2.get_device()
    if device != device2:
        why("device mismatch (%s vs %s)", device, device2)
        return False

    # ========== 4. 内存共享评分 ⭐ 关键启发式 ==========
    shared_data_score = self.score_fusion_memory(
        node1, node2,
        allow_mix_order_reduction=allow_mix_order_reduction
    )

    # 循环重排序优化
    if can_reorder and shared_data_score < config.score_fusion_memory_threshold:
        new_shared_data_score = self.shared_data_after_reordering_loop(node1, node2)
        if new_shared_data_score >= 0:
            shared_data_score = new_shared_data_score

    # ========== 5. 外部选择器检查 ==========
    if not V.choices.can_fuse(self, node1, node2, shared_data_score):
        return False

    # ========== 6. 垂直 vs 水平融合 ==========
    if node1.get_operation_names() & node2.ancestors:
        # node2 依赖 node1 的输出 → 垂直融合 (producer-consumer)
        return (
            self.can_fuse_vertical(node1, node2)
            and V.choices.can_fuse_vertical(self, node1, node2, shared_data_score)
            and self.get_backend(device).can_fuse_vertical(node1, node2)
        )
    else:
        # 节点独立但可能共享输入 → 水平融合
        return (
            V.choices.can_fuse_horizontal(self, node1, node2, shared_data_score)
            and self.get_backend(device).can_fuse_horizontal(node1, node2)
        )
```

---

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

**检查条件** (`can_fuse_vertical`, 5466行):

```python
def can_fuse_vertical(self, node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> bool:
    """
    检查 consumer (node2) 能否融合进 producer (node1)

    合法条件:
    - node2 的所有依赖要么由 node1 满足，要么可以在融合前调度
    - 读写的 MemoryDep 必须匹配（相同的索引表达式）
    """
    node1_buf_names = node1.get_buffer_names()
    remaining_deps_by_name = defaultdict(list)

    # 收集 node2 未满足的依赖
    for dep in node2.unmet_dependencies:
        name = self.mutation_renames.get(dep.name, dep.name)
        remaining_deps_by_name[name].append(dep)

    # 检查 node1 的写是否满足 node2 的读
    for write_dep in node1.read_writes.writes:
        remaining = remaining_deps_by_name.get(write_dep.name)
        if remaining:
            for read_dep in remaining:
                if self.fusable_read_and_write(read_dep, write_dep):
                    remaining.remove(read_dep)  # 匹配成功

    # 剩余的依赖不能与 node1 的输出冲突
    remaining_deps = OrderedSet(
        dep.name for dep in itertools.chain.from_iterable(remaining_deps_by_name.values())
    )

    if remaining_deps & node1_buf_names:
        # MemoryDep 不匹配：读写不同位置
        return False

    # 检查中间依赖
    for name in remaining_deps:
        op_name = self.name_to_buf[name].defining_op_name()
        if node1.get_operation_names() & self.name_to_fused_node[op_name].ancestors:
            return False  # 存在中间节点

    return True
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

---

### 4. 融合评分机制 (`score_fusion_memory`, 5607行)

用于量化融合的收益，基于**共享内存访问量**：

```python
def score_fusion_memory(
    self,
    node1: BaseSchedulerNode,
    node2: BaseSchedulerNode,
    allow_mix_order_reduction: bool = True
) -> int:
    """
    计算融合后能节省的内存访问量（字节数）

    评分越高 → 融合收益越大 → 更倾向融合
    """
    score = 0

    # 特殊情况：混合顺序规约
    if (allow_mix_order_reduction
        and MixOrderReduction.are_mix_order_reductions(node1, node2)):
        return MixOrderReduction.get_fusion_score(node1, node2)

    # 1. 垂直融合：省去中间缓冲区
    if node1.get_operation_names() & node2.ancestors:
        # node2 读取 node1 的输出
        for buf_name in node1.get_buffer_names():
            if buf_name in node2.used_buffer_names():
                buf_size = self.get_buffer_size(buf_name)
                score += buf_size  # 省去写入+读取

    # 2. 水平融合：共享输入读取
    common_reads = node1.used_buffer_names() & node2.used_buffer_names()
    for buf_name in common_reads:
        buf_size = self.get_buffer_size(buf_name)
        score += buf_size  # 共享加载

    return score
```

**评分阈值** (`config.score_fusion_memory_threshold`):
- 默认值通常为 1 (即任何正收益都融合)
- 可通过配置调整融合激进程度

---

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

#### 条件检查 (`can_fuse`, 267行)

```python
@classmethod
def can_fuse(cls, node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> bool:
    """检查两个 reduction 能否混合顺序融合"""

    # 1. 配置开关
    if not config.triton.mix_order_reduction:
        return False

    # 2. 必须都是 GPU 上的 reduction
    if not node1.is_gpu() or not node2.is_gpu():
        return False
    if not node1.is_reduction() or not node2.is_reduction():
        return False

    # 3. 无 producer-consumer 关系
    if (node1.ancestors & node2.get_operation_names()) or \
       (node2.ancestors & node1.get_operation_names()):
        return False

    # 4. ⭐ 核心检查：混合顺序
    if not cls.has_mix_reduction_orders(node1, node2):
        return False

    # 5. 必须有共享的 buffer 访问
    common_reads = MixOrderReduction.get_common_read(node1, node2)
    if len(common_reads) == 0:
        return False

    # 6. 工作负载大小检查（非严格模式可跳过）
    g1 = cls.get_numel_rnumel(node1)
    nrow = sympy.Max(g1[0], g1[1])
    ncol = sympy.Min(g1[0], g1[1])

    if not config.triton.mix_order_reduction_non_strict_mode:
        # 数据量要够大（> 5MB）
        if not V.graph.sizevars.evaluate_expr(sympy.Ge(nrow * ncol, 5 * 2**20)):
            return False
        # 行数至少是列数的 2 倍
        if not V.graph.sizevars.evaluate_expr(sympy.Ge(nrow, ncol * 2)):
            return False

    # 7. 连续访问检查
    contiguous_node = ...
    if not all(cls.is_contiguous_load(dep.name, contiguous_node)
               for dep in contiguous_node.read_writes.reads):
        return False

    # 8. 规约类型必须是 sum/prod
    return all(
        subnode.node.get_reduction_type() in {"sum", "prod"}
        for subnode in other_node.get_nodes()
        if subnode.is_reduction()
    )
```

#### 检查混合顺序

```python
@classmethod
def has_mix_reduction_orders(cls, node1, node2) -> bool:
    """检查是否为互换的规约维度"""
    g1 = cls.get_numel_rnumel(node1)  # (numel_1, rnumel_1)
    g2 = cls.get_numel_rnumel(node2)  # (numel_2, rnumel_2)

    # 检查是否为 transpose 关系
    # 例如: g1=(M, N), g2=(N, M)
    return tuple(g1) == tuple(reversed(g2))
```

---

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

#### 计算依赖 (`compute_dependencies`, 3160行)

```python
def compute_dependencies(self) -> None:
    """
    创建节点间的依赖边，处理 aliasing 和 mutation
    """
    name_to_users = defaultdict(DedupList)  # buffer → users 映射

    # 1. 处理 aliasing：共享同一个 user list
    for node in self.nodes:
        for buf1 in node.get_outputs():
            buf1_name = buf1.get_name()
            for buf2_name in buf1.get_aliases():
                # 将 alias 指向同一个 list
                if buf1_name in name_to_users and buf2_name in name_to_users:
                    # 合并两个 list
                    list1 = name_to_users[buf1_name]
                    list2 = name_to_users[buf2_name]
                    combined = list1 + list2
                    for key in name_to_users:
                        if name_to_users[key] is list1 or name_to_users[key] is list2:
                            name_to_users[key] = combined
                else:
                    # 共享同一个 list 对象
                    name_to_users[buf1_name] = name_to_users[buf2_name]

    # 2. 构建依赖边
    for node in self.nodes:
        for dep in node.read_writes.reads:
            add_user(dep.name, node)

    # 3. 处理 mutation
    for node in self.nodes:
        for mutation in node.get_mutations():
            self.mutation_renames[node.get_name()] = mutation
```

---

## 📊 关键数据结构

### BaseSchedulerNode 属性 (537行)

```python
@dataclasses.dataclass
class BaseSchedulerNode:
    # IR 节点
    node: Optional[ir.Operation] = None

    # 调度信息
    ancestors: OrderedSet[str]              # 所有祖先节点的名字
    min_order: int                          # 调度顺序下界
    max_order: int                          # 调度顺序上界

    # 依赖信息
    read_writes: dependencies.ReadWrites    # 读写依赖集合
    unmet_dependencies: OrderedSet[Dep]     # 未满足的依赖

    # 输出缓冲区
    outputs: list[SchedulerBuffer]          # 输出 buffer 列表
    outputs_by_name: dict[str, SchedulerBuffer]

    # 其他
    last_usage: OrderedSet[str]             # 最后使用的 buffer
    mutation_renames: dict[str, str]        # mutation 重命名映射
    group: tuple[device, tuple[shape, ...]] # (设备, 形状组)

    written: bool = False                   # 是否已写入代码
```

**关键方法：**

```python
def get_name(self) -> str:
    """获取节点名称（通常是 buf0, buf1 等）"""
    return self.node.get_operation_name()

def get_nodes(self) -> Sequence[BaseSchedulerNode]:
    """获取包含的所有子节点（FusedSchedulerNode 会重写）"""
    return [self]

def used_buffer_names(self) -> OrderedSet[str]:
    """获取使用的所有 buffer 名称"""
    return OrderedSet(
        dep.name for dep in itertools.chain(
            self.read_writes.reads,
            self.read_writes.writes
        )
    )
```

### FusedSchedulerNode (1870行)

```python
class FusedSchedulerNode(BaseSchedulerNode):
    """
    多个节点融合后的容器
    """
    def __init__(self, scheduler: Scheduler, snodes: list[BaseSchedulerNode]):
        self.scheduler = scheduler
        self.snodes = snodes  # 被融合的子节点列表

        # 合并所有子节点的属性
        self.ancestors = OrderedSet.union(*[n.ancestors for n in snodes])
        self.min_order = min(n.min_order for n in snodes)
        self.max_order = max(n.max_order for n in snodes)

        # 合并读写依赖
        self.read_writes = dependencies.ReadWrites.merge([n.read_writes for n in snodes])

        # 合并输出
        self.outputs = sum([n.outputs for n in snodes], [])

    def get_nodes(self) -> Sequence[BaseSchedulerNode]:
        """返回所有子节点"""
        return self.snodes

    def get_name(self) -> str:
        """使用第一个子节点的名字"""
        return self.snodes[0].get_name()
```

### SchedulerBuffer (425行)

```python
@dataclasses.dataclass
class SchedulerBuffer:
    """缓冲区包装器"""
    scheduler: Scheduler
    node: ir.Buffer                      # 底层 IR buffer
    defining_op: Optional[BaseSchedulerNode]  # 定义此 buffer 的操作
    users: list[NodeUser]                # 使用此 buffer 的节点

    def get_name(self) -> str:
        return self.node.get_name()

    def allocate(self) -> None:
        """生成分配代码"""
        if not self.node.should_allocate():
            return

        # 处理 inplace 优化
        if self.get_name() in V.kernel.inplace_update_buffers:
            input_buffer = ...
            V.graph.wrapper_code.codegen_inplace_reuse(input_buffer, self.node)
        else:
            V.graph.wrapper_code.codegen_allocation(self.node)
```

---

## 🎓 调度器的完整流程

```
输入: FX Graph 的 IR nodes (list[ir.Operation])
  ↓
┌─────────────────────────────────────────┐
│ 1. create_scheduler_node()             │
│    - 将 IR nodes 包装为 SchedulerNode   │
│    - 提取读写依赖                       │
└─────────────────────────────────────────┘
  ↓
┌─────────────────────────────────────────┐
│ 2. compute_dependencies()              │
│    - 构建 buffer → users 映射          │
│    - 处理 aliasing 和 mutation         │
└─────────────────────────────────────────┘
  ↓
┌─────────────────────────────────────────┐
│ 3. topological_sort_schedule()         │
│    - 拓扑排序保证依赖顺序               │
└─────────────────────────────────────────┘
  ↓
┌─────────────────────────────────────────┐
│ 4. compute_ancestors()                 │
│    - 计算每个节点的所有祖先             │
└─────────────────────────────────────────┘
  ↓
┌─────────────────────────────────────────┐
│ 5. ⭐ fuse_nodes() [多轮迭代]           │
│    ├─ can_fuse() 判断是否可融合        │
│    ├─ score_fusion_memory() 评分      │
│    └─ 创建 FusedSchedulerNode          │
└─────────────────────────────────────────┘
  ↓
┌─────────────────────────────────────────┐
│ 6. merge_loops()                       │
│    - 合并相同形状的循环                 │
└─────────────────────────────────────────┘
  ↓
┌─────────────────────────────────────────┐
│ 7. reorder_for_peak_memory()           │
│    - 重排序以减少峰值内存占用           │
└─────────────────────────────────────────┘
  ↓
┌─────────────────────────────────────────┐
│ 8. compute_last_usage()                │
│    - 计算每个 buffer 的最后使用位置     │
│    - 用于及时释放内存                   │
└─────────────────────────────────────────┘
  ↓
输出: 优化后的调度序列 → Codegen
```

---

## 💡 GraphFusionR1 集成建议

### 1. 自定义融合决策 - 替换启发式

**修改位置:** `Scheduler.can_fuse()` (5283行)

```python
def can_fuse(self, node1, node2, can_reorder=False):
    """在这里插入 LLM 调用"""

    # 原有的基础检查...
    if node1 is node2:
        return False
    if device1 != device2:
        return False

    # ⭐ 插入点：调用 LLM 推理
    if config.use_llm_fusion:
        # 1. 将图转换为文本
        graph_repr = self.graph_to_text(node1, node2)

        # 2. 调用 LLM
        llm_response = call_llm_for_fusion(
            graph_repr,
            hardware_spec=self.get_hardware_spec(),
            temperature=0.7
        )

        # 3. 解析 LLM 决策
        if llm_response.should_fuse:
            fusion_log.info(
                "LLM fusion: %s + %s (reason: %s)",
                node1.get_name(),
                node2.get_name(),
                llm_response.reasoning
            )
            return True
        else:
            fusion_log.info(
                "LLM no-fuse: %s + %s (reason: %s)",
                node1.get_name(),
                node2.get_name(),
                llm_response.reasoning
            )
            return False

    # 原有的启发式逻辑...
    shared_data_score = self.score_fusion_memory(node1, node2)
    if shared_data_score < config.score_fusion_memory_threshold:
        return False

    # ...
```

### 2. 图到文本转换 - LLM 输入格式

**实现位置:** 新增方法 `Scheduler.graph_to_text()`

```python
def graph_to_text(self, node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> str:
    """
    将两个节点转换为 LLM 可理解的文本格式
    """
    result = []

    # === Node1 信息 ===
    result.append(f"Node1: {node1.get_name()}")
    result.append(f"  Type: {type(node1).__name__}")

    # 操作类型
    if hasattr(node1.node, 'data'):
        data = node1.node.data
        if isinstance(data, ir.Pointwise):
            result.append(f"  Op: Pointwise")
        elif isinstance(data, ir.Reduction):
            result.append(f"  Op: Reduction({data.get_reduction_type()})")

    # 形状信息
    if node1.group:
        device, shapes = node1.group
        result.append(f"  Device: {device}")
        if shapes:
            result.append(f"  Shape: {shapes[0]}")

    # 读依赖
    reads = [dep for dep in node1.read_writes.reads if isinstance(dep, MemoryDep)]
    if reads:
        result.append(f"  Reads: {[f'{dep.name}[{dep.index}]' for dep in reads]}")

    # 写依赖
    writes = [dep for dep in node1.read_writes.writes if isinstance(dep, MemoryDep)]
    if writes:
        result.append(f"  Writes: {[f'{dep.name}[{dep.index}]' for dep in writes]}")

    result.append("")

    # === Node2 信息 ===
    result.append(f"Node2: {node2.get_name()}")
    # ... (类似 Node1)

    # === 依赖关系 ===
    result.append("")
    result.append("Dependency:")
    if node1.get_operation_names() & node2.ancestors:
        result.append("  Type: Vertical (Node2 depends on Node1's output)")
        common_buffers = node1.get_buffer_names() & node2.used_buffer_names()
        result.append(f"  Shared buffers: {list(common_buffers)}")
    else:
        result.append("  Type: Horizontal (Independent nodes)")
        common_reads = node1.used_buffer_names() & node2.used_buffer_names()
        result.append(f"  Shared inputs: {list(common_reads)}")

    # === 内存评分 ===
    score = self.score_fusion_memory(node1, node2)
    result.append(f"  Memory score: {score}")

    return "\n".join(result)
```

**输出示例:**

```
Node1: buf0
  Type: SchedulerNode
  Op: Pointwise
  Device: cuda:0
  Shape: (batch, 512)
  Reads: ['input[x0]', 'bias[0]']
  Writes: ['buf0[x0]']

Node2: buf1
  Type: SchedulerNode
  Op: Pointwise
  Device: cuda:0
  Shape: (batch, 512)
  Reads: ['buf0[x0]', 'weight[0]']
  Writes: ['buf1[x0]']

Dependency:
  Type: Vertical (Node2 depends on Node1's output)
  Shared buffers: ['buf0']
  Memory score: 2048
```

### 3. 收集训练数据 - SFT 数据集生成

**修改位置:** `Scheduler.fuse_nodes_once()` 和 `benchmark_fused_nodes()`

```python
def fuse_nodes_once(self, nodes, is_reorder_round=False):
    """在融合过程中收集数据"""
    fusion_decisions = []

    for node1, node2 in candidate_pairs:
        # 1. 记录融合决策
        can_fuse_result = self.can_fuse(node1, node2)

        # 2. 如果融合，记录性能
        if can_fuse_result:
            # 创建融合节点
            fused_node = FusedSchedulerNode(self, [node1, node2])

            # 基准测试
            if config.collect_fusion_data:
                # 分别测试
                time_separate = self.benchmark_nodes([node1, node2])
                # 融合测试
                time_fused = self.benchmark_nodes([fused_node])

                # 记录数据
                fusion_decisions.append({
                    'graph': self.graph_to_text(node1, node2),
                    'decision': 'fuse',
                    'time_separate': time_separate,
                    'time_fused': time_fused,
                    'speedup': time_separate / time_fused,
                    'memory_score': self.score_fusion_memory(node1, node2),
                })

    # 保存到文件
    if config.collect_fusion_data:
        self.save_fusion_data(fusion_decisions)

    return fused_nodes
```

### 4. Reward 信号 - RL 训练

**修改位置:** `benchmark_fused_nodes()` (3707行)

```python
def benchmark_fused_nodes(self, nodes: Sequence[BaseSchedulerNode]) -> tuple[float, str]:
    """
    基准测试融合节点，返回执行时间
    这里可以作为 RL 的 reward 信号
    """
    device = nodes[0].get_device()
    self.current_device = device
    backend = self.get_backend(device)

    # 执行基准测试
    exec_time_ms, kernel_code = backend.benchmark_fused_nodes(nodes)

    # ⭐ RL reward 计算
    if config.use_rl_fusion:
        # 主要奖励：执行时间倒数
        reward = 1000.0 / exec_time_ms  # ms → reward

        # 次要奖励：编译时间惩罚
        compile_time = self.get_last_compile_time()
        efficiency_reward = reward / (compile_time ** 0.1)

        # 记录到 RL buffer
        self.rl_buffer.add_reward(
            state=self.current_graph_state,
            action=self.last_fusion_action,
            reward=efficiency_reward
        )

    return exec_time_ms, kernel_code
```

### 5. 自定义 Backend - LLM 融合后端

**实现位置:** 新增文件 `pytorch/torch/_inductor/llm_fusion_backend.py`

```python
from torch._inductor.scheduler import BaseScheduling

class LLMFusionBackend(BaseScheduling):
    """
    LLM 驱动的图融合后端
    """
    def __init__(self, scheduler):
        super().__init__(scheduler)
        self.llm_client = initialize_llm_client()

    def can_fuse_vertical(self, node1, node2):
        """使用 LLM 判断垂直融合"""
        graph_text = self.scheduler.graph_to_text(node1, node2)

        prompt = f"""
        You are a deep learning compiler optimizer.

        Graph:
        {graph_text}

        Question: Should we fuse these two nodes?
        Consider:
        1. Memory access patterns
        2. Register pressure
        3. Data locality

        Answer with reasoning:
        """

        response = self.llm_client.chat(prompt)
        decision = parse_llm_decision(response)

        return decision.should_fuse
```

---

## 🔍 调试和日志

### 融合日志

```python
# 启用融合日志
import torch._logging
torch._logging.set_logs(fusion=True)

# 日志输出位置: 90-95行
fusion_log = torch._logging.getArtifactLogger(__name__, "fusion")
loop_ordering_log = torch._logging.getArtifactLogger(__name__, "loop_ordering")
```

**示例输出:**

```
[fusion] ===== attempting fusion (1/10): 25 nodes =====
[fusion] Fusing buf0 + buf1 (shared_data_score=2048)
[fusion] Cannot fuse buf2 + buf3 (reason: device mismatch)
[fusion] completed fusion round (1/10): fused 25 nodes into 18 nodes
```

### 可视化调度图

```python
# 设置环境变量
os.environ["INDUCTOR_WRITE_SCHEDULER_GRAPH"] = "1"

# 会生成 .dot 文件和 .png 图
# 位置: debug_draw_graph() (3098行)
```

---

## 📚 相关文件

| 文件 | 作用 |
|------|------|
| `torch/_inductor/ir.py` | IR 节点定义 (Pointwise, Reduction, etc.) |
| `torch/_inductor/dependencies.py` | 依赖类型定义 (MemoryDep, StarDep) |
| `torch/_inductor/codegen/triton.py` | Triton 代码生成 |
| `torch/_inductor/graph.py` | 图级别的优化 |
| `torch/_inductor/memory.py` | 内存规划优化 |
| `torch/_inductor/select_algorithm.py` | 算法选择（如 mm 实现） |

---

## 🎯 总结

`scheduler.py` 的核心职责：

1. **依赖分析** - 构建准确的数据流图
2. **节点融合** - 通过启发式规则合并操作
3. **循环优化** - 合并、重排序循环
4. **内存优化** - 减少峰值内存，优化数据局部性
5. **调度顺序** - 拓扑排序 + 性能导向重排

**对 GraphFusionR1 的价值：**

- `can_fuse()` 是完美的 LLM 介入点
- `score_fusion_memory()` 提供基准启发式
- `benchmark_fused_nodes()` 提供真实 reward
- 现有的依赖分析可直接用于图到文本转换

**下一步：**
1. 实现 `graph_to_text()` 转换器
2. 在 `can_fuse()` 中添加 LLM 调用钩子
3. 收集基准数据集（TorchBench + HuggingFace）
4. 训练 SFT 模型学习现有启发式
5. RL fine-tuning 优化真实性能

---

**参考资料:**
- PyTorch Inductor 文档: https://pytorch.org/docs/stable/torch.compiler.html
- TorchInductor 设计文档: `pytorch/torch/_inductor/README.md`
- 本项目技术规范: `GraphFusionR1.md`
- Inductor 架构分析: `inductor_architecture_analysis.md`
