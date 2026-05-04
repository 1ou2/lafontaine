"""Training script — supports multi-GPU DDP."""

import os
import sys
import json
import math
import time
import argparse
from datetime import datetime, timezone
from pathlib import Path
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.amp import GradScaler, autocast

from .config import ModelConfig, TrainConfig
from .model import PetitFabuliste
from .tokenizer import FabulisteTokenizer
from .dataloader import PretrainDataset, FableDataset, create_dataloader
from .inference import generate

# Fixed prompts for tracking generation quality over training
GENERATION_PROMPTS = [
    {"titre": "Le Corbeau et le Renard", "intention": None, "temperature": 0.8},
    {"titre": "Le Lion et la Souris", "intention": None, "temperature": 0.8},
    {"titre": "La Fourmi et la Cigale", "intention": "le travail et la paresse", "temperature": 0.8},
    {"titre": "", "intention": None, "temperature": 1.0},  # free generation
]
GENERATION_INTERVAL = 500  # steps between generation samples


def setup_distributed(rank: int, world_size: int, gpus: list[int]):
    """Initialize DDP process group."""
    os.environ["MASTER_ADDR"] = os.environ.get("MASTER_ADDR", "localhost")
    os.environ["MASTER_PORT"] = os.environ.get("MASTER_PORT", "29500")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(gpus[rank])


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def get_lr(step: int, config: TrainConfig) -> float:
    """Cosine learning rate schedule with linear warmup."""
    if step < config.warmup_steps:
        return config.lr * (step + 1) / config.warmup_steps
    if step >= config.max_steps:
        return config.lr * config.min_lr_ratio
    decay_ratio = (step - config.warmup_steps) / (config.max_steps - config.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return config.lr * (config.min_lr_ratio + (1.0 - config.min_lr_ratio) * coeff)


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    val_dataset,
    batch_size: int,
    eval_steps: int,
    device: torch.device,
    world_size: int = 1,
) -> float:
    """Compute average validation loss over eval_steps batches."""
    model.eval()
    raw_model = model.module if hasattr(model, "module") else model

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )
    val_iter = iter(val_loader)
    total_loss = 0.0
    count = 0

    for _ in range(eval_steps):
        try:
            batch = next(val_iter)
        except StopIteration:
            val_iter = iter(val_loader)
            batch = next(val_iter)

        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = raw_model(input_ids)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )
        total_loss += loss.item()
        count += 1

    model.train()
    return total_loss / count if count > 0 else float("inf")


@torch.inference_mode()
def generate_samples(
    model: torch.nn.Module,
    tokenizer: FabulisteTokenizer,
    device: torch.device,
    step: int,
    log_path: Path,
    wandb_module=None,
) -> list[dict]:
    """Generate sample texts and log them to JSONL + wandb."""
    model.eval()
    raw_model = model.module if hasattr(model, "module") else model
    samples = []
    for prompt_cfg in GENERATION_PROMPTS:
        text = generate(
            model=raw_model,
            tokenizer=tokenizer,
            titre=prompt_cfg["titre"] or "(libre)",
            intention=prompt_cfg["intention"],
            max_new_tokens=150,
            temperature=prompt_cfg["temperature"],
            top_k=50,
            top_p=0.9,
            stop_on_eos=False,
            device=device,
        )
        sample = {
            "step": step,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "titre": prompt_cfg["titre"] or "(libre)",
            "intention": prompt_cfg["intention"] or "",
            "temperature": prompt_cfg["temperature"],
            "generation": text,
        }
        samples.append(sample)

    # Append to JSONL file
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # Log to wandb as table
    if wandb_module:
        table = wandb_module.Table(
            columns=["step", "titre", "intention", "temperature", "generation"]
        )
        for s in samples:
            table.add_data(s["step"], s["titre"], s["intention"], s["temperature"], s["generation"])
        wandb_module.log({"generations": table}, step=step)

    model.train()
    return samples


def train(rank: int, world_size: int, train_config: TrainConfig, model_config: ModelConfig):
    """Main training function — runs on each DDP process."""
    distributed = world_size > 1
    if distributed:
        setup_distributed(rank, world_size, train_config.gpus)

    device = torch.device(f"cuda:{train_config.gpus[rank]}")
    is_master = rank == 0

    # Force unbuffered stdout in spawned subprocesses
    sys.stdout.reconfigure(line_buffering=True)

    # Seed
    torch.manual_seed(train_config.seed + rank)
    torch.cuda.manual_seed(train_config.seed + rank)

    # Model
    model = PetitFabuliste(model_config).to(device)
    if is_master:
        print(f"Model parameters: {model.count_parameters():,}", flush=True)

    if distributed:
        model = DDP(model, device_ids=[train_config.gpus[rank]])

    raw_model = model.module if distributed else model

    # Optimizer — separate weight decay groups
    decay_params = []
    no_decay_params = []
    for name, param in raw_model.named_parameters():
        if param.requires_grad:
            if "norm" in name or "bias" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": train_config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=train_config.lr,
        betas=(0.9, 0.95),
        fused=True,
    )

    # Dataset
    tokenizer = FabulisteTokenizer(train_config.tokenizer_path)

    if train_config.stage in (1, 2):
        dataset = PretrainDataset(
            os.path.join(train_config.data_dir, "train"), model_config.max_seq_len
        )
        # Validation dataset
        val_dir = os.path.join(train_config.data_dir, "val")
        val_dataset = None
        if os.path.isdir(val_dir) and list(Path(val_dir).glob("*.bin")):
            val_dataset = PretrainDataset(val_dir, model_config.max_seq_len)
            if is_master:
                print(f"Validation set: {len(val_dataset):,} sequences", flush=True)
    else:
        dataset = FableDataset(
            os.path.join(train_config.data_dir, "fables.jsonl"),
            tokenizer,
            model_config.max_seq_len,
        )
        val_dataset = None

    dataloader = create_dataloader(
        dataset,
        batch_size=train_config.batch_size,
        distributed=distributed,
        rank=rank,
        world_size=world_size,
        seed=train_config.seed,
    )

    # Resume from checkpoint
    start_step = 0
    if train_config.resume_from:
        ckpt = torch.load(train_config.resume_from, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
            start_step = ckpt["step"] + 1
            if is_master:
                print(f"Resumed from step {start_step} (with optimizer state)", flush=True)
        else:
            if is_master:
                print(f"Loaded model weights from {train_config.resume_from} (step {ckpt['step']}, fresh optimizer)", flush=True)

    # Training loop
    output_dir = Path(train_config.output_dir) / f"stage{train_config.stage}"
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = Path("logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    generations_log = logs_dir / f"generations_stage{train_config.stage}.jsonl"
    checkpoints_log = logs_dir / f"checkpoints.log"

    # Compute total tokens for epoch tracking
    total_tokens = len(dataset) * (model_config.max_seq_len + 1)

    model.train()
    data_iter = iter(dataloader)
    grad_accum = train_config.gradient_accumulation_steps
    tokens_per_step = train_config.batch_size * grad_accum * model_config.max_seq_len * world_size

    if is_master:
        try:
            import wandb
            wandb.init(
                project=train_config.wandb_project,
                name=train_config.wandb_run,
                config={
                    "model": vars(model_config),
                    "train": vars(train_config),
                },
            )
        except ImportError:
            wandb = None
    else:
        wandb = None

    if is_master:
        start_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{start_time}] Training started — stage={train_config.stage} "
              f"gpus={train_config.gpus} batch_size={train_config.batch_size} "
              f"grad_accum={grad_accum} max_steps={train_config.max_steps}", flush=True)

    best_val_loss = float("inf")

    for step in range(start_step, train_config.max_steps):
        t0 = time.perf_counter()

        # Update learning rate
        lr = get_lr(step, train_config)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # Accumulation loop
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0

        for micro_step in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                if hasattr(dataloader.sampler, "set_epoch"):
                    dataloader.sampler.set_epoch(step)
                data_iter = iter(dataloader)
                batch = next(data_iter)

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            sync_context = model.no_sync() if (distributed and micro_step < grad_accum - 1) else nullcontext()

            with sync_context:
                with autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model(input_ids)
                    loss = torch.nn.functional.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        labels.view(-1),
                        ignore_index=-100,
                    )
                    loss = loss / grad_accum

                loss.backward()
            loss_accum += loss.item()

        # Gradient clipping (returns grad norm before clipping)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip).item()
        optimizer.step()

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        # Logging
        if is_master and step % train_config.log_interval == 0:
            tokens_per_sec = (
                train_config.batch_size
                * model_config.max_seq_len
                * grad_accum
                * world_size
                / dt
            )
            epoch = (step * tokens_per_step) / total_tokens
            now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            print(
                f"[{now}] step={step:6d} loss={loss_accum:.4f} lr={lr:.2e} "
                f"grad_norm={grad_norm:.2f} dt={dt*1000:.0f}ms tok_s={tokens_per_sec:.0f} epoch={epoch:.2f}",
                flush=True,
            )
            if wandb:
                wandb.log(
                    {
                        "loss": loss_accum,
                        "lr": lr,
                        "grad_norm": grad_norm,
                        "tokens_per_sec": tokens_per_sec,
                        "epoch": epoch,
                    },
                    step=step,
                )

        # Periodic evaluation on validation set
        if is_master and val_dataset and step % train_config.eval_interval == 0:
            val_loss = evaluate(
                model=model,
                val_dataset=val_dataset,
                batch_size=train_config.batch_size,
                eval_steps=train_config.eval_steps,
                device=device,
                world_size=world_size,
            )
            now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{now}] step={step:6d} val_loss={val_loss:.4f}", flush=True)
            if wandb:
                wandb.log({"val_loss": val_loss}, step=step)

            # Save best checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = output_dir / "best.pt"
                torch.save(
                    {
                        "step": step,
                        "model": raw_model.state_dict(),
                        "model_config": vars(model_config),
                        "val_loss": val_loss,
                    },
                    best_path,
                )
                print(f"[{now}] New best model (val_loss={val_loss:.4f}) → {best_path}", flush=True)

        # Periodic generation samples
        if is_master and step % GENERATION_INTERVAL == 0:
            generate_samples(
                model=model,
                tokenizer=tokenizer,
                device=device,
                step=step,
                log_path=generations_log,
                wandb_module=wandb,
            )

        # Save checkpoint
        if is_master and step > 0 and step % train_config.save_interval == 0:
            ckpt_path = output_dir / f"step_{step:06d}.pt"
            torch.save(
                {
                    "step": step,
                    "model": raw_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "model_config": vars(model_config),
                    "train_config": vars(train_config),
                },
                ckpt_path,
            )
            ckpt_size_gb = ckpt_path.stat().st_size / 1e9
            now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            ckpt_msg = f"[{now}] step={step} loss={loss_accum:.4f} path={ckpt_path} size={ckpt_size_gb:.1f}GB"
            print(f"Saved checkpoint: {ckpt_path} ({ckpt_size_gb:.1f}GB)", flush=True)
            with open(checkpoints_log, "a") as f:
                f.write(ckpt_msg + "\n")

    # Final save
    if is_master:
        final_path = output_dir / "final.pt"
        torch.save(
            {
                "step": train_config.max_steps,
                "model": raw_model.state_dict(),
                "model_config": vars(model_config),
            },
            final_path,
        )
        print(f"Training complete. Final model saved to {final_path}", flush=True)
        if wandb:
            wandb.finish()

    cleanup_distributed()


def main():
    parser = argparse.ArgumentParser(description="Train Petit Fabuliste")
    parser.add_argument("--stage", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="checkpoints")
    parser.add_argument("--tokenizer-path", type=str, default="tokenizer")
    parser.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU ids (e.g. 0,1,2)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=100000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--wandb-project", type=str, default="fabulist")
    parser.add_argument("--wandb-run", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    gpus = [int(g) for g in args.gpus.split(",")]
    world_size = len(gpus)

    train_config = TrainConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        tokenizer_path=args.tokenizer_path,
        stage=args.stage,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        save_interval=args.save_interval,
        eval_interval=args.eval_interval,
        eval_steps=args.eval_steps,
        gpus=gpus,
        resume_from=args.resume,
        wandb_project=args.wandb_project,
        wandb_run=args.wandb_run,
        seed=args.seed,
    )
    model_config = ModelConfig()

    if world_size > 1:
        torch.multiprocessing.spawn(
            train,
            args=(world_size, train_config, model_config),
            nprocs=world_size,
            join=True,
        )
    else:
        train(0, 1, train_config, model_config)


if __name__ == "__main__":
    main()
