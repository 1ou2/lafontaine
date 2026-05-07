# Running DeepSeek-V4-Flash with vLLM

## Model

- **Model**: `deepseek-ai/DeepSeek-V4-Flash`
- **Architecture**: MoE (Mixture of Experts), 284B total params, 13B activated per token
- **Precision**: FP4+FP8 mixed precision
- **Size on disk**: ~160GB (46 safetensor shards)
- **License**: MIT

## Hardware Requirements

- 4x H100 GPUs (80GB each)
- PCIe connectivity is sufficient (NVLink not required)

## Software Requirements

- Python 3.10+
- vLLM >= 0.20.1
- `deep_gemm` (FP8 kernel backend, required for DeepSeek V4)

### Install dependencies

```bash
uv pip install vllm
uv pip install "deep_gemm @ git+https://github.com/deepseek-ai/DeepGEMM.git" --no-build-isolation
```

## Download Model

The xet storage backend has auth issues. Disable it and use standard HTTPS:

```bash
export HF_HUB_DISABLE_XET=1
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
hf download deepseek-ai/DeepSeek-V4-Flash
```

Model is cached at: `~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Flash/`

## Serve

```bash
export HF_HUB_DISABLE_XET=1
vllm serve deepseek-ai/DeepSeek-V4-Flash \
  --tensor-parallel-size 4 \
  --trust-remote-code \
  --max-model-len 131072 \
  --kv-cache-dtype fp8_e5m2 2>&1 | tee vllm.log
```

### Key flags

| Flag | Reason |
|------|--------|
| `--tensor-parallel-size 4` | Shard across 4 GPUs |
| `--trust-remote-code` | Model uses custom code |
| `--max-model-len 131072` | 128K context window |
| `--kv-cache-dtype fp8_e5m2` | Required by DeepSeek V4 (does not support `auto`) |

## Query (OpenAI-compatible API)

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-ai/DeepSeek-V4-Flash",
    "messages": [{"role": "user", "content": "Hello!"}],
    "temperature": 1.0,
    "top_p": 1.0
  }'
```

## Persistent session (survives SSH disconnect)

Run inside a tmux session:

```bash
tmux new -s vllm
# then run the serve command above
# detach with Ctrl+B, D
# reattach with: tmux attach -t vllm
```

## Troubleshooting

| Issue | Fix |
|-------|-----|
| 401 Unauthorized from xet/CAS server | `export HF_HUB_DISABLE_XET=1` before download/serve |
| `DeepGEMM backend is not available` | Install `deep_gemm` from GitHub (see above) |
| `only supports fp8 kv-cache format` | Add `--kv-cache-dtype fp8_e5m2` |
| xet log permission denied warnings | `sudo chown -R $USER:$USER ~/.cache/huggingface/xet/` |
