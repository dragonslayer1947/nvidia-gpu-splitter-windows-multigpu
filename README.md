# GPU Splitter

Run large open-source LLMs (like Qwen 2.5 32B) across multiple NVIDIA GPUs on Windows.

## What It Does

GPU Splitter automatically detects your NVIDIA GPUs, calculates optimal tensor split ratios based on available VRAM, and distributes model inference across all GPUs. This lets you run models that are too large for a single GPU.

**Example:** Qwen 2.5 32B at Q5 quantization (~23GB) won't fit on a single 20GB GPU, but splits cleanly across 2x 20GB GPUs.

## How It Works

- Uses **llama-cpp-python** with CUDA tensor splitting as the inference engine
- Loads **GGUF quantized models** for maximum VRAM efficiency
- Distributes weight tensors across GPUs proportionally to free VRAM
- Provides an interactive terminal chat with streaming output

## Requirements

- Windows 10/11
- 2+ NVIDIA GPUs with CUDA support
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

# Or download a specific model
python src/main.py download qwen25-32b-q4
```

### 4. Run Chat

```bash
# Interactive model selection + chat
python src/main.py run

# Or specify a model directly
python src/main.py run --model models/qwen2.5-32b-instruct-q4_k_m.gguf

# With custom settings
python src/main.py run --model path/to/model.gguf --ctx 8192 --temp 0.8
```

## Chat Commands

| Command   | Description                          |
|-----------|--------------------------------------|
| `/stats`  | Show VRAM usage and generation speed |
| `/clear`  | Clear conversation history           |
| `/system` | Change the system prompt             |
| `/model`  | Show current model info              |
| `/help`   | Show all commands                    |
| `/quit`   | Exit the chat                        |

## CLI Commands

| Command    | Description                              |
|------------|------------------------------------------|
| `info`     | Show GPU info, VRAM, and system status   |
| `list`     | List local and recommended models        |
| `download` | Download a model from HuggingFace        |
| `run`      | Load model across GPUs and start chat    |

## Configuration

Edit `config/default.yaml` to change defaults:

```yaml
gpu:
  tensor_split: "auto"    # or [0.5, 0.5] for manual
  vram_reserve_mb: 1500   # VRAM reserved per GPU

inference:
  n_ctx: 4096             # context window
  flash_attn: true        # Flash Attention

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
| Qwen 2.5 14B Instruct | Q8_0 | ~15 GB | Fits on single GPU |

## How Tensor Splitting Works

1. Each weight tensor in the model is assigned to a GPU based on split ratios
2. KV cache is also distributed proportionally
3. During inference, cross-GPU data transfer happens via CUDA peer-to-peer
4. On PCIe 4.0, overhead is typically 5-15% for token generation

## License

MIT
