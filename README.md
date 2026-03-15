# GPU Splitter

Run large open-source LLMs (like Qwen 2.5 32B) across multiple NVIDIA GPUs on Windows.

## What It Does

GPU Splitter automatically detects your NVIDIA GPUs, calculates optimal tensor split ratios based on available VRAM, and distributes model inference across all GPUs. This lets you run models that are too large for a single GPU.

**Example:** Qwen 2.5 32B at Q5 quantization (~23GB) won't fit on a single 20GB GPU, but splits cleanly across 2x 20GB GPUs.

## Features

- **Multi-GPU tensor splitting** with automatic VRAM-based ratio calculation
- **Interactive chat** with rich markdown rendering and syntax highlighting
- **OpenAI-compatible API server** for use with any client library
- **Benchmarking** to measure tokens/sec across your GPU setup
- **Session management** with save/load/export conversations
- **Model hub** with curated recommendations and arbitrary HuggingFace downloads
- **VRAM monitoring** with OOM prediction and warnings
- **GGUF validation** to detect corrupted model files before loading

## Requirements

- Windows 10/11
- 1+ NVIDIA GPUs with CUDA support
- Python 3.10+
- NVIDIA drivers installed (no CUDA toolkit needed)

## Quick Start

### 1. Setup Environment

```powershell
# Run the setup script (creates venv, installs dependencies with CUDA support)
.\setup_env.ps1
```

Or manually:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
pip install pynvml huggingface-hub pyyaml prompt-toolkit rich click
```

### 2. Check Your GPUs

```bash
python src/main.py info
```

### 3. Download a Model

```bash
# Interactive model picker
python src/main.py download

# Download a specific recommended model
python src/main.py download qwen25-32b-q4

# Download from any HuggingFace repo
python src/main.py download --repo Qwen/Qwen2.5-72B-Instruct-GGUF
```

### 4. Run Chat

```bash
# Interactive model selection + chat
python src/main.py run

# Or specify a model directly
python src/main.py run --model models/qwen2.5-32b-instruct-q4_k_m.gguf

# With custom settings
python src/main.py run --model path/to/model.gguf --ctx 8192 --temp 0.8

# Manual GPU split (e.g., give more to GPU 1)
python src/main.py run --split "0.4,0.6"
```

### 5. Benchmark

```bash
python src/main.py benchmark --model path/to/model.gguf --runs 3
```

### 6. API Server

```bash
# Start OpenAI-compatible server
python src/main.py serve --model path/to/model.gguf --port 8000

# Then use with any OpenAI client:
# OPENAI_BASE_URL=http://localhost:8000/v1
```

## Chat Commands

| Command            | Description                              |
|--------------------|------------------------------------------|
| `/stats`           | Show GPU VRAM usage and generation speed |
| `/clear`           | Clear conversation history               |
| `/system [prompt]` | View or change the system prompt         |
| `/model`           | Show model info and generation settings  |
| `/save [name]`     | Save conversation to a file              |
| `/load <name>`     | Load a saved conversation                |
| `/sessions`        | List all saved sessions                  |
| `/export [file]`   | Export chat as markdown                  |
| `/temp <value>`    | Change temperature (0.0-2.0)            |
| `/ctx`             | Show estimated context token usage       |
| `/raw`             | Toggle markdown/raw output mode          |
| `/help`            | Show all commands                        |
| `/quit`            | Exit (auto-saves session)                |

## CLI Commands

| Command     | Description                                    |
|-------------|------------------------------------------------|
| `info`      | Show GPU info, VRAM, and system status         |
| `list`      | List local and recommended models              |
| `download`  | Download a model from HuggingFace              |
| `run`       | Load model across GPUs and start chat          |
| `benchmark` | Measure inference speed (tokens/sec, TTFT)     |
| `serve`     | Start OpenAI-compatible API server             |

## Configuration

Edit `config/default.yaml` to change defaults:

```yaml
gpu:
  tensor_split: "auto"    # or [0.5, 0.5] for manual
  vram_reserve_mb: 1500   # Reserved per GPU for KV cache + CUDA overhead

inference:
  n_ctx: 4096             # context window
  flash_attn: true        # Flash Attention (recommended for Ada/Ampere+)

generation:
  temperature: 0.7
  max_tokens: 2048
```

## Recommended Models for 2x 20GB GPUs

| Model | Quant | Size | Notes |
|-------|-------|------|-------|
| Qwen 2.5 32B Instruct | Q5_K_M | ~23 GB | Best quality for 40GB total |
| Qwen 2.5 32B Instruct | Q4_K_M | ~19 GB | More headroom for context |
| DeepSeek R1 Distill 32B | Q5_K_M | ~23 GB | Strong reasoning |
| DeepSeek R1 Distill 32B | Q4_K_M | ~19 GB | Reasoning, lighter |
| Qwen 2.5 14B Instruct | Q8_0 | ~15 GB | Fits on single GPU |
| Llama 3.1 8B Instruct | Q8_0 | ~8 GB | Fast, good for testing |

## How Tensor Splitting Works

1. Each weight tensor in the model is assigned to a GPU based on split ratios
2. KV cache is also distributed proportionally
3. During inference, cross-GPU data transfer happens via CUDA peer-to-peer
4. On PCIe 4.0, overhead is typically 5-15% for token generation
5. Split ratios are auto-calculated proportional to free VRAM per GPU

## License

MIT
