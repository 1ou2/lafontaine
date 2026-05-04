"""Generate synthetic fables to expand the fine-tuning dataset.

Two modes:
  - rewrite: Create variations of existing fables (same moral, different characters/setting)
  - synthetic: Generate entirely new fables from random themes

Output is appended to data/stage3/fables_generated.jsonl.

Usage:
    python -u -m src.generate_fables --mode rewrite --count 500
    python -u -m src.generate_fables --mode synthetic --count 500
    python -u -m src.generate_fables --mode all --count 1000

Environment variables:
    OPENAI_API_KEY — API key (can also use --api-key)
    OPENAI_BASE_URL — Base URL for the API (default: https://api.openai.com/v1)
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

try:
    import openai
except ImportError:
    openai = None


INPUT_PATH = Path("data/stage3/fables.jsonl")
OUTPUT_PATH = Path("data/stage3/fables_generated.jsonl")

# ---------------------------------------------------------------------------
# Themes and characters for synthetic generation
# ---------------------------------------------------------------------------

THEMES = [
    "la flatterie conduit à la perte",
    "l'orgueil précède la chute",
    "la ruse triomphe de la force",
    "l'union fait la force",
    "la prudence vaut mieux que l'audace",
    "la persévérance mène au succès",
    "l'apparence est trompeuse",
    "la liberté vaut mieux que la richesse",
    "l'ingratitude est le vice des puissants",
    "la modestie est une vertu",
    "la gourmandise est un vilain défaut",
    "la paresse mène à la ruine",
    "la sagesse vient avec l'expérience",
    "il ne faut pas juger sur les apparences",
    "les petits peuvent vaincre les grands",
    "la jalousie empoisonne l'âme",
    "la patience est récompensée",
    "la vanité rend aveugle",
    "l'amitié sincère est un trésor",
    "la cupidité est source de malheur",
    "il faut se méfier des beaux parleurs",
    "la simplicité est préférable au luxe",
    "le travail est la clé du bonheur",
    "la solidarité sauve des dangers",
    "il ne faut pas convoiter le bien d'autrui",
    "la vérité finit toujours par triompher",
    "la colère est mauvaise conseillère",
    "le savoir est plus précieux que l'or",
    "la bonté est toujours récompensée",
    "les promesses faciles sont rarement tenues",
    "la peur est mauvaise compagne",
    "l'ambition démesurée conduit au désastre",
    "la nature a ses raisons que la raison ignore",
    "la liberté n'a pas de prix",
    "la jeunesse est imprudente",
    "la vieillesse apporte la sagesse",
    "la justice est parfois aveugle",
    "le mensonge a les jambes courtes",
    "la générosité appelle la générosité",
    "il faut savoir se contenter de ce que l'on a",
    "la cruauté se retourne contre son auteur",
    "l'entraide est la loi de la nature",
    "la méchanceté se punit elle-même",
    "il faut écouter les conseils des sages",
    "l'expérience vaut mieux que les livres",
    "la force sans la sagesse est inutile",
    "les faibles ont besoin de protection",
    "la confiance aveugle est dangereuse",
    "le courage n'est pas l'absence de peur",
    "la douceur vaut mieux que la violence",
]

ANIMALS = [
    "le Renard", "le Loup", "l'Agneau", "le Lion", "la Souris",
    "le Corbeau", "la Cigogne", "le Héron", "l'Âne", "le Cheval",
    "le Cerf", "la Brebis", "le Serpent", "l'Aigle", "le Hibou",
    "la Fourmi", "le Grillon", "la Cigale", "le Chat", "le Rat",
    "la Tortue", "le Lièvre", "le Singe", "l'Ours", "le Coq",
    "la Poule", "le Paon", "la Belette", "la Grenouille", "le Bœuf",
    "le Chien", "le Pigeon", "la Colombe", "le Cygne", "le Canard",
    "le Perroquet", "la Pie", "le Moineau", "l'Hirondelle", "le Rossignol",
    "la Chèvre", "le Bouc", "le Taureau", "la Vache", "le Mouton",
    "le Cochon", "le Crocodile", "l'Éléphant", "la Panthère", "le Tigre",
    "l'Écureuil", "le Hérisson", "la Chouette", "le Faucon", "la Mouche",
    "l'Abeille", "la Guêpe", "l'Araignée", "le Papillon", "la Chenille",
]

SETTINGS = [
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

def generate_rewrite(client, model: str, fable: dict, temperature: float) -> dict | None:
    """Generate a rewrite variation of an existing fable."""
    # Pick random characters different from the original
    chars = random.sample(ANIMALS, 2)
    setting = random.choice(SETTINGS)

    user_msg = REWRITE_USER.format(
        titre=fable["titre"],
        texte=fable["texte"],
        char1=chars[0],
        char2=chars[1],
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


def generate_synthetic(client, model: str, temperature: float) -> dict | None:
    """Generate a completely new synthetic fable."""
    theme = random.choice(THEMES)
    chars = random.sample(ANIMALS, 2)
    setting = random.choice(SETTINGS)

    user_msg = SYNTHETIC_USER.format(
        theme=theme,
        char1=chars[0],
        char2=chars[1],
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
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"),
                        help="API key (default: OPENAI_API_KEY env var)")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                        help="API base URL")
    parser.add_argument("--model", default="gpt-4o-mini",
                        help="Model to use (default: gpt-4o-mini)")
    parser.add_argument("--temperature", type=float, default=0.9,
                        help="Sampling temperature (default: 0.9)")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="Delay between API calls in seconds (default: 0.5)")
    args = parser.parse_args()

    if not args.api_key:
        print("ERROR: No API key. Set OPENAI_API_KEY or use --api-key")
        return

    # Load source fables for rewrites
    source_fables = []
    if INPUT_PATH.exists():
        with open(INPUT_PATH, "r", encoding="utf-8") as f:
            source_fables = [json.loads(l) for l in f if l.strip()]
    print(f"Source fables available: {len(source_fables)}")

    if args.mode in ("rewrite", "all") and not source_fables:
        print("ERROR: No source fables found. Run prepare_fables.py first.")
        return

    # Load already generated
    existing_titles = load_existing_generated(OUTPUT_PATH)
    print(f"Already generated: {len(existing_titles)}")

    # Setup client
    client = openai.OpenAI(api_key=args.api_key, base_url=args.base_url)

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
            print(f"Generating {n_rewrite} rewrite variations")
            print(f"{'='*60}")

            for i in range(n_rewrite):
                fable = random.choice(source_fables)
                result = generate_rewrite(client, args.model, fable, args.temperature)

                if result is None:
                    errors += 1
                    print(f"  ✗ [{i+1}/{n_rewrite}] Failed (source: {fable['titre']})")
                elif result["titre"] in existing_titles:
                    duplicates += 1
                    print(f"  ○ [{i+1}/{n_rewrite}] Duplicate: {result['titre']}")
                else:
                    out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                    out_f.flush()
                    existing_titles.add(result["titre"])
                    new_count += 1
                    print(f"  ✓ [{i+1}/{n_rewrite}] {result['titre']} ({len(result['texte'])} chars)")

                time.sleep(args.delay)

        # Generate synthetic
        if n_synthetic > 0:
            print(f"\n{'='*60}")
            print(f"Generating {n_synthetic} synthetic fables")
            print(f"{'='*60}")

            for i in range(n_synthetic):
                result = generate_synthetic(client, args.model, args.temperature)

                if result is None:
                    errors += 1
                    print(f"  ✗ [{i+1}/{n_synthetic}] Failed")
                elif result["titre"] in existing_titles:
                    duplicates += 1
                    print(f"  ○ [{i+1}/{n_synthetic}] Duplicate: {result['titre']}")
                else:
                    out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                    out_f.flush()
                    existing_titles.add(result["titre"])
                    new_count += 1
                    print(f"  ✓ [{i+1}/{n_synthetic}] {result['titre']} ({len(result['texte'])} chars)")

                time.sleep(args.delay)

    print(f"\n{'='*60}")
    print(f"Done! {new_count} new fables, {duplicates} duplicates, {errors} errors")
    print(f"Total in {OUTPUT_PATH}: {len(existing_titles)} fables")


if __name__ == "__main__":
    main()
