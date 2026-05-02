"""Model and training configuration."""

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    d_model: int = 1024
    n_layers: int = 32
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 128
    d_ff: int = 4096
    vocab_size: int = 32768
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5


@dataclass
class TrainConfig:
    # Paths
    data_dir: str = "data"
    output_dir: str = "checkpoints"
    tokenizer_path: str = "tokenizer"

    # Training
    stage: int = 1
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    max_steps: int = 100000
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 2000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 42

    # Multi-GPU
    gpus: list[int] = field(default_factory=lambda: [0])

    # Logging
    log_interval: int = 10
    save_interval: int = 1000
    eval_interval: int = 1000
    eval_steps: int = 50
    wandb_project: str = "petit-fabuliste"
    wandb_run: str | None = None

    # Resume
    resume_from: str | None = None


SPECIAL_TOKENS = {
    "bos": "<|bos|>",
    "eos": "<|eos|>",
    "pad": "<|pad|>",
    "titre": "<|titre|>",
    "intention": "<|intention|>",
    "fable": "<|fable|>",
    "morale": "<|morale|>",
}
