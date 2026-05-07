"""Annotate fables with morale and intention using an LLM API.

Reads fables from data/stage3/fables.jsonl, calls an LLM to extract the moral
and generate a thematic intention for each fable, then writes the annotated
version to data/stage3/fables_annotated.jsonl.

Output format (one JSON per line):
    {"auteur": "...", "titre": "...", "livre": "...", "texte": "...", "morale": "...", "intention": "..."}

Usage:
    # For local model (e.g., DeepSeek via ollama or vLLM):
    python -u -m src.annotate_fables --base-url http://localhost:8000/v1 --model deepseek-ai/DeepSeek-V4-Flash
    
    # For OpenAI API:
    python -u -m src.annotate_fables --api-key YOUR_KEY --model gpt-4o-mini

Environment variables:
    OPENAI_API_KEY — API key (optional, required only for remote APIs like OpenAI)
    OPENAI_BASE_URL — Base URL for the API (default: https://api.openai.com/v1)
"""

import argparse
import json
import os
import time
from pathlib import Path

try:
    import openai
except ImportError:
    openai = None


INPUT_PATH = Path("data/stage3/fables.jsonl")
OUTPUT_PATH = Path("data/stage3/fables_annotated.jsonl")

SYSTEM_PROMPT = """\
Tu es un expert en littérature française classique, spécialisé dans les fables.
Pour chaque fable qu'on te présente, tu dois extraire :
1. La MORALE : les vers ou la phrase qui constituent la leçon morale de la fable.
   Ce sont souvent les derniers vers, ou parfois les premiers (morale annoncée).
   Copie-les exactement tels qu'ils apparaissent dans le texte.
   Si la morale n'est pas explicite dans le texte, écris "implicite".
2. L'INTENTION : un résumé thématique en français et en une courte phrase (5-10 mots) qui décrit
   le sujet ou la leçon de la fable. Par exemple : "la flatterie et la vanité",
   "la persévérance triomphe de la vitesse", "l'ingratitude des puissants".

Réponds UNIQUEMENT en JSON avec les clés "morale" et "intention". Pas d'explication."""

USER_TEMPLATE = """\
Fable : {titre}
Auteur : {auteur}

{texte}"""


def annotate_fable(client, model: str, entry: dict) -> dict:
    """Call the LLM to annotate a single fable."""
    user_msg = USER_TEMPLATE.format(
        titre=entry["titre"],
        auteur=entry["auteur"],
        texte=entry["texte"],
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.1,
        max_tokens=500,
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content
    result = json.loads(content)

    return {
        "morale": result.get("morale", ""),
        "intention": result.get("intention", ""),
    }


def load_already_annotated(output_path: Path) -> set[str]:
    """Load keys of already-annotated fables."""
    done = set()
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                key = f"{entry['auteur']}::{entry['titre']}::{entry.get('livre', '')}"
                done.add(key)
    return done


def main():
    if openai is None:
        print("ERROR: openai package not installed. Run: pip install openai")
        return

    parser = argparse.ArgumentParser(description="Annotate fables with morale and intention via LLM")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"),
                        help="API key (optional, required only for remote APIs)")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                        help="API base URL (default: https://api.openai.com/v1 for OpenAI, or http://localhost:8000/v1 for local models)")
    parser.add_argument("--model", default="gpt-4o-mini",
                        help="Model to use (default: gpt-4o-mini). For local DeepSeek: deepseek-ai/DeepSeek-V4-Flash")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="Delay between API calls in seconds (default: 0.5)")
    args = parser.parse_args()

    # API key is optional for local models
    if "localhost" not in args.base_url and not args.api_key:
        print("ERROR: No API key for remote API. Set OPENAI_API_KEY or use --api-key")
        return

    # Load input fables
    if not INPUT_PATH.exists():
        print(f"ERROR: {INPUT_PATH} not found. Run prepare_fables.py first.")
        return

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        fables = [json.loads(l) for l in f if l.strip()]

    print(f"Loaded {len(fables)} fables from {INPUT_PATH}")

    # Load already annotated
    already_done = load_already_annotated(OUTPUT_PATH)
    print(f"Already annotated: {len(already_done)}")

    # Setup client (api_key is optional for local models)
    client = openai.OpenAI(api_key=args.api_key or "not-needed", base_url=args.base_url)

    # Annotate
    new_count = 0
    errors = 0

    with open(OUTPUT_PATH, "a", encoding="utf-8") as out_f:
        for i, fable in enumerate(fables):
            key = f"{fable['auteur']}::{fable['titre']}::{fable.get('livre', '')}"
            if key in already_done:
                continue

            try:
                annotation = annotate_fable(client, args.model, fable)
                annotated = {**fable, **annotation}
                out_f.write(json.dumps(annotated, ensure_ascii=False) + "\n")
                out_f.flush()
                already_done.add(key)
                new_count += 1

                status = "✓" if annotation["morale"] != "implicite" else "○"
                print(f"  {status} [{i+1}/{len(fables)}] {fable['titre']} — {annotation['intention']}")

            except Exception as e:
                errors += 1
                print(f"  ERROR [{i+1}/{len(fables)}] {fable['titre']}: {e}")

            time.sleep(args.delay)

    print(f"\nDone! {new_count} newly annotated, {errors} errors")
    print(f"Total annotated: {len(already_done)} in {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
