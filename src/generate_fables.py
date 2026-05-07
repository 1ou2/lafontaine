"""Generate synthetic fables to expand the fine-tuning dataset.

Two modes:
  - rewrite: Create variations of existing fables (same moral, different characters/setting)
  - synthetic: Generate entirely new fables from random themes

Themes, animals, and settings are extracted dynamically from
data/stage3/fables_annotated.jsonl instead of static lists.

Output is appended to data/stage3/fables_generated.jsonl.

Usage:
    # Local DeepSeek model:
    python -u -m src.generate_fables --mode rewrite --count 500 \
        --base-url http://localhost:8000/v1 --model deepseek-ai/DeepSeek-V4-Flash
    python -u -m src.generate_fables --mode synthetic --count 500 \
        --base-url http://localhost:8000/v1 --model deepseek-ai/DeepSeek-V4-Flash
    python -u -m src.generate_fables --mode all --count 1000 \
        --base-url http://localhost:8000/v1 --model deepseek-ai/DeepSeek-V4-Flash

    # OpenAI API:
    python -u -m src.generate_fables --mode all --count 1000 --api-key YOUR_KEY

Environment variables:
    OPENAI_API_KEY — API key (optional for local models)
    OPENAI_BASE_URL — Base URL for the API (default: https://api.openai.com/v1)
"""

import argparse
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    import openai
except ImportError:
    openai = None


INPUT_PATH = Path("data/stage3/fables_annotated.jsonl")
OUTPUT_PATH = Path("data/stage3/fables_generated.jsonl")

# ---------------------------------------------------------------------------
# Dynamic extraction of themes, animals, and settings from annotated fables
# ---------------------------------------------------------------------------

# Pattern to find animals/characters in fable titles and texts
# Matches "le/la/l'/les/un/une + Capitalized word" typical of fable characters
_CHAR_PATTERN = re.compile(
    r"\b((?:le|la|l[''']|les|un|une)\s+[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+)",
    re.UNICODE,
)

# Known fable setting keywords to extract from texts
_SETTING_INDICATORS = [
    (r"\b(?:dans|en)\s+(?:une?\s+)?(?:forêt|bois)[\w\s]*", "dans une forêt profonde"),
    (r"\bau\s+bord\s+(?:d[''']un\s+)?(?:ruisseau|rivière|fleuve)", "au bord d'un ruisseau"),
    (r"\b(?:dans|en)\s+(?:une?\s+)?basse-cour", "dans une basse-cour"),
    (r"\b(?:sur|dans)\s+(?:un\s+)?chemin", "sur un chemin de campagne"),
    (r"\b(?:dans|en)\s+(?:un\s+)?jardin", "dans un jardin royal"),
    (r"\b(?:au\s+pied|sous)\s+(?:d[''']un\s+)?(?:chêne|arbre)", "au pied d'un grand chêne"),
    (r"\b(?:dans|en)\s+(?:une?\s+)?(?:prairie|pré)", "dans une prairie fleurie"),
    (r"\b(?:au\s+sommet|sur)\s+(?:d['''])?(?:une?\s+)?montagne", "au sommet d'une montagne"),
    (r"\b(?:dans|en)\s+(?:un\s+)?village", "dans un village paisible"),
    (r"\b(?:au\s+bord|près)\s+(?:de\s+)?(?:la\s+)?mer", "au bord de la mer"),
    (r"\b(?:dans|en)\s+(?:un\s+)?(?:palais|château)", "dans un palais somptueux"),
    (r"\b(?:sur|au\s+bord)\s+(?:d[''']un\s+|des\s+)?(?:étang|mare)", "sur les rives d'un étang"),
    (r"\b(?:dans|en)\s+(?:une?\s+)?(?:grotte|caverne)", "dans une grotte obscure"),
    (r"\b(?:dans|au\s+milieu)\s+(?:d[''']un\s+)?champ", "au milieu d'un champ de blé"),
    (r"\b(?:dans|en)\s+(?:un\s+)?verger", "dans un verger au printemps"),
    (r"\b(?:sur|dans)\s+(?:les?\s+)?(?:rives?|berges?)\s+(?:d[''']un\s+)?(?:lac|fleuve)", "sur les rives d'un lac"),
    (r"\b(?:dans|sur)\s+(?:un\s+)?marais", "dans un marais brumeux"),
    (r"\b(?:dans|sur)\s+(?:une?\s+)?(?:route|grand\s+chemin)", "sur une grand-route poussiéreuse"),
]

# Fallback settings for when extraction yields too few
_FALLBACK_SETTINGS = [
    "dans une forêt profonde",
    "au bord d'un ruisseau",
    "dans une basse-cour",
    "sur un chemin de campagne",
    "dans un jardin royal",
    "au pied d'un grand chêne",
    "dans une prairie fleurie",
    "au sommet d'une montagne",
    "dans un village paisible",
    "au bord de la mer",
    "dans un palais somptueux",
    "sur les rives d'un étang",
    "dans une grotte obscure",
    "au milieu d'un champ de blé",
    "dans un verger au printemps",
]


def extract_themes_animals_settings(fables: list[dict]) -> tuple[list[str], list[str], list[str]]:
    """Extract themes, animal characters, and settings from annotated fables."""
    # --- Themes: use the 'intention' field directly ---
    themes = list({f["intention"] for f in fables if f.get("intention") and f["intention"] != "implicite"})

    # --- Animals: extract from titles ---
    animal_counts: dict[str, int] = {}
    for fable in fables:
        # Extract from title
        for match in _CHAR_PATTERN.finditer(fable.get("titre", "")):
            char = match.group(1).strip()
            # Normalize: "l'Aigle" -> "l'Aigle"
            char = re.sub(r"['']", "'", char)
            animal_counts[char] = animal_counts.get(char, 0) + 1

    # Keep characters that appear at least once, sorted by frequency
    animals = [char for char, _ in sorted(animal_counts.items(), key=lambda x: -x[1])]

    # --- Settings: match patterns in text ---
    settings_found: set[str] = set()
    for fable in fables:
        text = fable.get("texte", "")
        for pattern, setting_label in _SETTING_INDICATORS:
            if re.search(pattern, text, re.IGNORECASE):
                settings_found.add(setting_label)

    settings = list(settings_found) if len(settings_found) >= 5 else _FALLBACK_SETTINGS

    return themes, animals, settings

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

REWRITE_SYSTEM = """\
Tu es un fabuliste français du XVIIe siècle, héritier de La Fontaine.
On te présente une fable existante. Tu dois en écrire une VARIATION :
- Même morale / leçon fondamentale
- Personnages DIFFÉRENTS (autres animaux, autre contexte)
- Structure narrative similaire (situation, péripétie, dénouement, morale)
- Style en vers libres, rimes suivies ou croisées
- Registre classique (vocabulaire XVIIe-XVIIIe siècle)
- La morale doit être EXPLICITE en fin de fable (2-4 vers)
- Longueur : 15 à 40 vers

Réponds UNIQUEMENT avec le JSON suivant, sans explication :
{"titre": "...", "texte": "...", "morale": "...", "intention": "..."}

Le champ "texte" contient la fable complète (avec la morale intégrée).
Le champ "morale" contient UNIQUEMENT les vers de morale.
Le champ "intention" est un résumé thématique en 5-10 mots."""

REWRITE_USER = """\
Voici la fable originale à réécrire avec des personnages et un cadre DIFFÉRENTS :

Titre : {titre}
---
{texte}
---

Écris une variation de cette fable. Utilise ces personnages : {char1} et {char2}.
Cadre : {setting}."""

SYNTHETIC_SYSTEM = """\
Tu es un fabuliste français du XVIIe siècle, dans la tradition de La Fontaine.
Tu dois écrire une fable ORIGINALE respectant ces contraintes :
- Personnages principaux : animaux personnifiés
- Structure : situation initiale, péripétie/conflit, dénouement, morale explicite
- Style : vers libres ou réguliers, rimes suivies ou croisées
- Registre : classique, vocabulaire du XVIIe-XVIIIe siècle
- La morale doit être EXPLICITE (2-4 vers en fin de fable)
- Longueur : 15 à 40 vers

Réponds UNIQUEMENT avec le JSON suivant, sans explication :
{"titre": "...", "texte": "...", "morale": "...", "intention": "..."}

Le champ "texte" contient la fable complète (avec la morale intégrée).
Le champ "morale" contient UNIQUEMENT les vers de morale.
Le champ "intention" est un résumé thématique en 5-10 mots."""

SYNTHETIC_USER = """\
Écris une fable originale sur le thème suivant : « {theme} »

Personnages principaux : {char1} et {char2}
Cadre : {setting}

Inspire-toi du style de La Fontaine : vers de longueur variable, rimes,
registre classique, et une morale explicite en fin de fable."""


# ---------------------------------------------------------------------------
# Generation logic
# ---------------------------------------------------------------------------

def generate_rewrite(client, model: str, fable: dict, temperature: float,
                     animals: list[str], settings: list[str]) -> dict | None:
    """Generate a rewrite variation of an existing fable."""
    # Pick random characters different from the original
    chars = random.sample(animals, min(2, len(animals)))
    setting = random.choice(settings)

    user_msg = REWRITE_USER.format(
        titre=fable["titre"],
        texte=fable["texte"],
        char1=chars[0],
        char2=chars[1] if len(chars) > 1 else chars[0],
        setting=setting,
    )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": REWRITE_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            temperature=temperature,
            max_tokens=1500,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        result = json.loads(content)

        # Validate required fields
        if not result.get("titre") or not result.get("texte"):
            return None
        if len(result["texte"]) < 100:
            return None

        return {
            "auteur": "Synthétique (réécriture)",
            "titre": result["titre"],
            "livre": "",
            "texte": result["texte"],
            "morale": result.get("morale", ""),
            "intention": result.get("intention", ""),
            "source": f"rewrite:{fable['auteur']}:{fable['titre']}",
        }
    except (json.JSONDecodeError, KeyError, Exception) as e:
        return None


def generate_synthetic(client, model: str, temperature: float,
                       themes: list[str], animals: list[str], settings: list[str]) -> dict | None:
    """Generate a completely new synthetic fable."""
    theme = random.choice(themes)
    chars = random.sample(animals, min(2, len(animals)))
    setting = random.choice(settings)

    user_msg = SYNTHETIC_USER.format(
        theme=theme,
        char1=chars[0],
        char2=chars[1] if len(chars) > 1 else chars[0],
        setting=setting,
    )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYNTHETIC_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            temperature=temperature,
            max_tokens=1500,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        result = json.loads(content)

        # Validate
        if not result.get("titre") or not result.get("texte"):
            return None
        if len(result["texte"]) < 100:
            return None

        return {
            "auteur": "Synthétique",
            "titre": result["titre"],
            "livre": "",
            "texte": result["texte"],
            "morale": result.get("morale", ""),
            "intention": result.get("intention", ""),
            "source": f"synthetic:{theme}",
        }
    except (json.JSONDecodeError, KeyError, Exception) as e:
        return None


def load_existing_generated(output_path: Path) -> set[str]:
    """Load titles of already-generated fables."""
    titles = set()
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                titles.add(entry.get("titre", ""))
    return titles


def main():
    if openai is None:
        print("ERROR: openai package not installed. Run: pip install openai")
        return

    parser = argparse.ArgumentParser(description="Generate synthetic fables via LLM")
    parser.add_argument("--mode", required=True, choices=["rewrite", "synthetic", "all"],
                        help="Generation mode")
    parser.add_argument("--count", type=int, default=100,
                        help="Number of fables to generate (default: 100)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of parallel workers (default: 1). Set higher for local vLLM (e.g., 16-32).")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"),
                        help="API key (optional for local models)")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                        help="API base URL (default: https://api.openai.com/v1, or http://localhost:8000/v1 for local)")
    parser.add_argument("--model", default="gpt-4o-mini",
                        help="Model to use (default: gpt-4o-mini). For local: deepseek-ai/DeepSeek-V4-Flash")
    parser.add_argument("--temperature", type=float, default=0.9,
                        help="Sampling temperature (default: 0.9)")
    args = parser.parse_args()

    # API key is optional for local models
    if "localhost" not in args.base_url and not args.api_key:
        print("ERROR: No API key for remote API. Set OPENAI_API_KEY or use --api-key")
        return

    # Load source fables (annotated)
    source_fables = []
    if INPUT_PATH.exists():
        with open(INPUT_PATH, "r", encoding="utf-8") as f:
            source_fables = [json.loads(l) for l in f if l.strip()]
    print(f"Source fables available: {len(source_fables)}")

    if not source_fables:
        print(f"ERROR: No source fables found at {INPUT_PATH}. Run annotate_fables.py first.")
        return

    # Extract themes, animals, settings dynamically from annotated fables
    themes, animals, settings = extract_themes_animals_settings(source_fables)
    print(f"Extracted: {len(themes)} themes, {len(animals)} characters, {len(settings)} settings")

    # Load already generated
    existing_titles = load_existing_generated(OUTPUT_PATH)
    print(f"Already generated: {len(existing_titles)}")

    # Setup client (api_key is optional for local models)
    client = openai.OpenAI(api_key=args.api_key or "not-needed", base_url=args.base_url)

    # Determine how many of each type to generate
    if args.mode == "rewrite":
        n_rewrite = args.count
        n_synthetic = 0
    elif args.mode == "synthetic":
        n_rewrite = 0
        n_synthetic = args.count
    else:  # all
        n_rewrite = args.count // 2
        n_synthetic = args.count - n_rewrite

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_count = 0
    errors = 0
    duplicates = 0

    with open(OUTPUT_PATH, "a", encoding="utf-8") as out_f:
        # Generate rewrites
        if n_rewrite > 0:
            print(f"\n{'='*60}")
            print(f"Generating {n_rewrite} rewrite variations (workers={args.workers})")
            print(f"{'='*60}")

            def _do_rewrite(_i):
                fable = random.choice(source_fables)
                return _i, fable, generate_rewrite(client, args.model, fable, args.temperature, animals, settings)

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(_do_rewrite, i): i for i in range(n_rewrite)}
                for future in as_completed(futures):
                    i, fable, result = future.result()
                    if result is None:
                        errors += 1
                        print(f"  \u2717 [{new_count+errors+duplicates}/{n_rewrite}] Failed (source: {fable['titre']})")
                    elif result["titre"] in existing_titles:
                        duplicates += 1
                        print(f"  \u25cb [{new_count+errors+duplicates}/{n_rewrite}] Duplicate: {result['titre']}")
                    else:
                        out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                        out_f.flush()
                        existing_titles.add(result["titre"])
                        new_count += 1
                        print(f"  \u2713 [{new_count+errors+duplicates}/{n_rewrite}] {result['titre']} ({len(result['texte'])} chars)")

        # Generate synthetic
        if n_synthetic > 0:
            print(f"\n{'='*60}")
            print(f"Generating {n_synthetic} synthetic fables (workers={args.workers})")
            print(f"{'='*60}")

            def _do_synthetic(_i):
                return _i, generate_synthetic(client, args.model, args.temperature, themes, animals, settings)

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(_do_synthetic, i): i for i in range(n_synthetic)}
                for future in as_completed(futures):
                    i, result = future.result()
                    if result is None:
                        errors += 1
                        print(f"  \u2717 [{new_count+errors+duplicates}/{n_synthetic}] Failed")
                    elif result["titre"] in existing_titles:
                        duplicates += 1
                        print(f"  \u25cb [{new_count+errors+duplicates}/{n_synthetic}] Duplicate: {result['titre']}")
                    else:
                        out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                        out_f.flush()
                        existing_titles.add(result["titre"])
                        new_count += 1
                        print(f"  \u2713 [{new_count+errors+duplicates}/{n_synthetic}] {result['titre']} ({len(result['texte'])} chars)")

    print(f"\n{'='*60}")
    print(f"Done! {new_count} new fables, {duplicates} duplicates, {errors} errors")
    print(f"Total in {OUTPUT_PATH}: {len(existing_titles)} fables")


if __name__ == "__main__":
    main()
