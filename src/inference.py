"""Inference — generate fables from a trained model."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import ModelConfig, SPECIAL_TOKENS
from .model import PetitFabuliste
from .tokenizer import FabulisteTokenizer


@torch.inference_mode()
def generate(
    model: PetitFabuliste,
    tokenizer: FabulisteTokenizer,
    titre: str,
    intention: str | None = None,
    max_new_tokens: int = 1024,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    stop_on_eos: bool = True,
    device: torch.device = torch.device("cuda"),
) -> str:
    """Generate a fable given a title and optional intention.

    Args:
        model: trained PetitFabuliste model
        tokenizer: associated tokenizer
        titre: title of the fable
        intention: optional narrative description
        max_new_tokens: maximum tokens to generate
        temperature: sampling temperature
        top_k: top-k filtering
        top_p: nucleus sampling threshold
        device: target device

    Returns:
        Generated fable text (decoded).
    """
    model.eval()

    # Build prompt tokens
    prompt_ids = [tokenizer.bos_id, tokenizer.special_token_id("titre")]
    prompt_ids.extend(tokenizer.encode(titre))
    if intention:
        prompt_ids.append(tokenizer.special_token_id("intention"))
        prompt_ids.extend(tokenizer.encode(intention))
    prompt_ids.append(tokenizer.special_token_id("fable"))

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = tokenizer.eos_id

    # Prefill: process the full prompt
    kv_caches = None
    logits, kv_caches = model(input_ids, kv_caches=None, start_pos=0)
    logits = logits[:, -1, :]  # (1, vocab_size)

    generated = []
    start_pos = input_ids.size(1)

    for _ in range(max_new_tokens):
        # Sample next token
        next_token = _sample(logits, temperature, top_k, top_p)
        generated.append(next_token.item())

        if stop_on_eos and next_token.item() == eos_id:
            break

        # Decode step: single token
        next_input = torch.tensor([[next_token.item()]], dtype=torch.long, device=device)
        logits, kv_caches = model(next_input, kv_caches=kv_caches, start_pos=start_pos)
        logits = logits[:, -1, :]
        start_pos += 1

    # Decode full sequence
    all_ids = prompt_ids + generated
    return tokenizer.decode(all_ids, skip_special_tokens=False)


def _sample(
    logits: torch.Tensor, temperature: float, top_k: int, top_p: float
) -> torch.Tensor:
    """Sample a token from logits with temperature, top-k, and top-p."""
    if temperature <= 0:
        return logits.argmax(dim=-1)

    logits = logits / temperature

    # Top-k filtering
    if top_k > 0:
        top_k_values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        min_top_k = top_k_values[:, -1].unsqueeze(-1)
        logits = torch.where(logits < min_top_k, torch.full_like(logits, float("-inf")), logits)

    # Top-p (nucleus) filtering
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        # Remove tokens with cumulative probability above threshold
        sorted_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
        sorted_logits[sorted_mask] = float("-inf")
        # Scatter back
        logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def main():
    parser = argparse.ArgumentParser(description="Generate fables with Petit Fabuliste")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--tokenizer-path", type=str, default="tokenizer")
    parser.add_argument("--titre", type=str, required=True, help="Title of the fable")
    parser.add_argument("--intention", type=str, default=None, help="Optional narrative intention")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_config = ModelConfig(**ckpt["model_config"])

    model = PetitFabuliste(model_config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tokenizer = FabulisteTokenizer(args.tokenizer_path)

    # Generate
    output = generate(
        model=model,
        tokenizer=tokenizer,
        titre=args.titre,
        intention=args.intention,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        device=device,
    )

    print(output)


if __name__ == "__main__":
    main()
