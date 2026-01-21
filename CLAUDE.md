# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**GraphFusionR1** is a research project applying reinforcement learning (R1-style reasoning) to optimize deep learning compiler graph fusion, specifically targeting PyTorch's Inductor backend. The goal is to move beyond rule-based heuristics to discover non-obvious fusion opportunities that minimize kernel count and optimize memory access patterns.

## Project Structure

```
agent-r1/
├── pytorch/              # Full PyTorch source code (cloned from pytorch/pytorch)
├── related_work/         # R1 research papers (PDFs)
│   ├── agent-r1.pdf
│   ├── autothink.pdf
│   ├── compiler-r1.pdf
│   ├── mmsearch-r1.pdf
│   ├── search-r1.pdf
│   ├── ui-r1.pdf
│   ├── video-r1.pdf
│   ├── vision-r1.pdf
│   └── vlm-r1.pdf
├── GraphFusionR1.md     # technical specification
└── CLAUDE.md            # This file
```

### Key Directories

- **`pytorch/`**: Complete clone of the official PyTorch repository. This is where you'll implement custom backends and graph optimization logic. Key subdirectories:
  - `torch/_inductor/`: Inductor backend implementation (primary modification target)
  - `torch/fx/`: FX graph manipulation APIs
  - `torch/_dynamo/`: Graph capture infrastructure
  - `test/inductor/`: Inductor test suite
  - See `pytorch/CLAUDE.md` for PyTorch-specific development guidelines

- **`related_work/`**: Research papers covering R1-style reasoning approaches across different domains (agents, compilers, vision, etc.)

## Architecture Concepts

### Core Pipeline (Planned)
1. **Graph Capture**: Use `torch._dynamo` to intercept FX Graph from `torch.compile()`
2. **Custom Backend**: Implement `llm_graph_fusion_backend()` that hooks into PyTorch's compilation stack
3. **Graph Reasoning**: LLM analyzes graph structure and suggests optimizations (fuse, reorder, replace, split operations)
4. **Lowering**: Pass optimized graph to `torchinductor` and `triton` for kernel generation

### Action Space
- `fuse(u, v)`: Merge adjacent nodes into single fusion group
- `reorder(path)`: Optimize execution order for cache locality
- `replace(subgraph, pattern_id)`: Swap subgraph with optimized variant (e.g., FlashAttention)
- `split(u)`: Break large fusion group to avoid register spilling

### Generic Hardware Spec (GHS)
The system uses hardware-agnostic capacity tokens rather than specific GPU models:
- `Peak_FLOPS`, `Mem_BW`, `L1_L2_Cache`, `Max_Reg_Count`

## Implementation Approach

### Custom Backend Location

Implement the LLM-driven fusion backend in `pytorch/torch/_inductor/` or as a custom backend that wraps Inductor. The backend function signature:

```python
def llm_graph_fusion_backend(gm: torch.fx.GraphModule, example_inputs):
    # 1. Extract graph structure and convert to LLM-readable format
    # 2. Call LLM with system prompt + graph description
    # 3. Parse LLM response and apply transformations
    # 4. Pass modified graph to Inductor
    return torch.compile(gm, backend="inductor", options=...)
```

### Graph-to-Text Converter

Implement in a separate utility module to serialize `gm.graph` into structured text that includes:
- Node operations (`call_function`, `call_module`, etc.)
- Tensor shapes and dtypes
- Data flow edges
- Memory layout information

Format example: `Node(name="add_1", op="call_function", target=torch.add, args=(%mul, %bias), shape=(batch, 512))`

## Implementation Plan (MVP Phases)

**Phase 1**: Environment setup with PyTorch Nightly, TorchBench, target model selection (ResNet-18 or BERT-Tiny)

**Phase 2**: Develop custom backend hook to intercept and modify FX graphs, implement graph-to-text converter

**Phase 3**: Prompt engineering for LLM-driven optimization with CoT reasoning about memory access and data locality

**Phase 4**: Automation of LLM suggestions with latency/memory benchmarking (Eager vs Inductor Default vs Inductor+LLM)

## Training Methodology (Future)

### Cold Start SFT
- Extract subgraphs from TorchBench/HuggingFace models
- Use MCTS or exhaustive search on small graphs to find optimal fusion
- Generate CoT annotations explaining fusion decisions (structural analysis → memory constraints → performance projection)

### Reinforcement Learning
- Primary reward: Measured kernel latency on target hardware
- Efficiency reward: `1.0 / (Execution_Time * Compilation_Time^k)`
- Correctness verification via tensor hash checks

## Development Workflow

### Setting Up PyTorch Development Environment

The `pytorch/` directory contains the full PyTorch source. To build and develop:

1. **Install dependencies**: Follow `pytorch/README.md` installation instructions
2. **Build PyTorch from source**: See PyTorch docs for platform-specific build instructions
3. **Key build commands** (from `pytorch/` directory):
   - `python setup.py develop` - Install PyTorch in development mode
   - `python tools/generate_torch_version.py` - Generate version file if needed

### Working with PyTorch Internals

- **FX Graph manipulation**: Import from `torch.fx`, see examples in `pytorch/torch/fx/`
- **Inductor backend**: Core compiler logic in `pytorch/torch/_inductor/`
- **Custom backends**: Reference `pytorch/torch/_dynamo/backends/` for backend implementation patterns
- **Testing**: Use `torch.testing._internal.common_utils` (see `pytorch/CLAUDE.md`)

### Key Python Modules

- `torch.fx.GraphModule` - FX graph representation
- `torch._inductor.compile` - Inductor compilation entry point
- `torch._dynamo.optimize()` / `torch.compile()` - Graph capture APIs
- `torch.fx.passes` - Graph transformation passes

## Dependencies

- PyTorch source (included in `pytorch/`)
- TorchBench or TorchVision models (for benchmarking)
- Triton (for kernel codegen, bundled with PyTorch)

## Target Benchmarks

- TorchBench (official PyTorch benchmark suite)
- HuggingFace Transformers models
- TIMM (PyTorch Image Models)
- Evaluation models: ResNet-50, BERT, Llama-7B/70B

## Quick Reference: Key File Paths

### PyTorch Internals
- `pytorch/torch/_inductor/` - Inductor backend implementation
- `pytorch/torch/_inductor/graph.py` - Graph representation
- `pytorch/torch/_inductor/lowering.py` - Lowering to Triton
- `pytorch/torch/_inductor/pattern_matcher.py` - Pattern matching for fusion
- `pytorch/torch/_dynamo/backends/` - Custom backend examples
- `pytorch/torch/fx/graph.py` - FX graph data structures
- `pytorch/torch/fx/passes/` - Graph transformation passes
- `pytorch/test/inductor/` - Inductor test suite

### Project Files
- `plan.md` - Step-by-step MVP implementation plan (Chinese)
- `GraphFusionR1.md` - Detailed technical specification (English)
- `inductor_architecture_analysis.md` - **PyTorch Inductor architecture analysis and modification guide** (Chinese) - comprehensive analysis of where to implement GraphFusionR1
- `related_work/compiler-r1.pdf` - R1 approach applied to compilers
- `related_work/agent-r1.pdf` - General R1 agent framework
