# 🦊 Petit Fabuliste

> *« La raison du plus petit est toujours la meilleure. »*
> — Adapté de La Fontaine

---

## Présentation

**Petit Fabuliste** est un projet de recherche personnelle dont l'objectif est de construire
et d'entraîner un petit modèle de langue (LLM) **from scratch**, spécialisé dans la génération
de fables en français à la manière de **Jean de La Fontaine**.

Ce projet est mené par une seule personne, avec un budget limité, et est intégralement
documenté dans une série de vidéos YouTube. Il a deux ambitions complémentaires :

- **Technique** : apprendre à construire un LLM de bout en bout, de l'architecture
  au fine-tuning, en passant par la collecte des données et l'entraînement distribué.
- **Pédagogique** : démontrer qu'un petit modèle très spécialisé, entraîné par une seule
  personne avec des ressources limitées, peut produire des résultats remarquables sur
  une tâche précise.

---

## Motivation

Les grands modèles de langue commerciaux comme GPT-4 sont impressionnants, mais ils
soulèvent une question fondamentale : **a-t-on vraiment besoin de centaines de milliards
de paramètres pour exceller sur une tâche précise ?**

Ce projet tente d'y répondre en choisissant une tâche exigeante et culturellement riche :
générer des fables en vers à la manière de La Fontaine. La tâche est contrainte, mesurable,
et immédiatement évaluable par n'importe quel francophone — ce qui en fait un terrain
d'expérimentation idéal pour un petit modèle.

L'objectif n'est pas de construire un modèle généraliste. C'est de construire un modèle
**minuscule mais excellent sur une tâche unique**.

---

## La tâche cible

Le modèle doit être capable de générer des fables en français respectant les caractéristiques
stylistiques de l'œuvre de La Fontaine :

- Une **structure narrative** claire : personnages animaux, situation, retournement, morale
- Un **style classique** du XVIIe siècle : vocabulaire, tournures, registre de langue
- Une **forme poétique** : vers rimés, rythme, découpage en strophes
- Une **morale explicite** en fin de fable

---

## Architecture

Le modèle est un **Transformer decoder-only** de type LLaMA, totalisant **554 millions
de paramètres**.

| Paramètre | Valeur |
|-----------|--------|
| `d_model` | 1024 |
| `n_layers` | 32 |
| `n_heads` | 8 |
| `n_kv_heads` | 2 (GQA ratio 4:1) |
| `head_dim` | 128 |
| `d_ff` | 4096 (SwiGLU) |
| `vocab_size` | 32 768 |
| `max_seq_len` | 2048 |

Caractéristiques principales :

- **Grouped Query Attention (GQA)** — 8 têtes Q, 2 têtes K/V partagées (ratio 4:1).
  Réduit la mémoire du KV-cache à l'inférence sans dégradation de qualité.
- **RoPE** (θ = 10 000) — encodage positionnel rotatif, bonne extrapolation aux
  longueurs non vues et capture naturelle du rythme des vers.
- **RMSNorm** (pré-normalisation) — plus rapide que LayerNorm, stabilise
  l'entraînement des transformers profonds.
- **SwiGLU MLP** — surpasse ReLU/GELU à budget de paramètres équivalent.
- **Pas de biais** — simplifie le modèle sans impact sur la performance.
- **Embeddings non liés** — la tête de sortie se spécialise indépendamment
  de la matrice d'embedding d'entrée.

Toutes les dimensions sont des puissances de 2 pour un usage optimal des tensor cores.

### Tokenizer

| Paramètre | Valeur |
|-----------|--------|
| Algorithme | BPE (Byte-Pair Encoding) |
| Vocabulaire | 32 768 tokens |
| Normalisation | NFC unicode |
| Pré-tokenisation | Regex (style GPT-4) |
| Décodeur | ByteFallback |
| Tokens spéciaux | `<\|bos\|>`, `<\|eos\|>`, `<\|pad\|>`, `<\|titre\|>`, `<\|intention\|>`, `<\|fable\|>`, `<\|morale\|>` |

---

## Données d'entraînement

L'entraînement est divisé en trois stages progressifs :

| Stage | Objectif | Tokens | Sources |
|-------|----------|--------|---------|
| **1** — Pré-entraînement | Français général | ~4.5B | FineWeb2 FR, Gutenberg FR |
| **2** — Continued pre-training | Français littéraire classique | ~1B | Gutenberg FR, Wikisource FR |
| **3** — Fine-tuning | Génération de fables | ~2M | La Fontaine, Florian, Houdar de La Motte, Coupey, Lachambeaudie, Viennet, Le Bailly + synthétiques |

### Stage 1 — Pré-entraînement général

Apprend au modèle le français dans toute sa généralité : grammaire, vocabulaire,
syntaxe, structures de phrases.

| Source | Documents | Tokens (est.) | Licence |
|--------|-----------|---------------|---------|
| FineWeb2 FR | 20M | ~4B | ODC-BY |
| Gutenberg FR | ~3K livres | ~500M | Domaine public |

Tokenisation parallèle via `encode_batch()` (backend Rust). Les données sont découpées
en shards binaires de 100M tokens (`uint16`) et séparées en train/val (98%/2%).

### Stage 2 — Continued pre-training littéraire

Fait basculer la distribution du modèle vers le français littéraire classique.
Entraîné avec un learning rate réduit (5e-5) depuis le meilleur checkpoint du Stage 1.

| Source | Tokens (est.) | Licence |
|--------|---------------|---------|
| Gutenberg FR | ~600M | Domaine public |
| Wikisource FR | ~400M | CC BY-SA |

### Stage 3 — Fine-tuning fables

Spécialise le modèle sur la génération de fables dans le style de La Fontaine.

Les fables sont téléchargées depuis Wikisource puis annotées par un LLM :

| Source | Fables | Statut |
|--------|--------|--------|
| La Fontaine (Livres I–XII) | 241 | ✓ Téléchargées |
| Viennet | ~200 | ✓ Téléchargées |
| Houdar de La Motte | 119 | ✓ Téléchargées |
| Florian (Livres I–V) | 113 | ✓ Téléchargées |
| Coupey (Livres I–V) | 99 | ✓ Téléchargées |
| Lachambeaudie (1854 + 1865) | ~440 | Disponibles |
| Le Bailly | ~70 | ✓ Téléchargées |
| **Sous-total authentiques** | **~1280** | |

Le corpus est ensuite augmenté par génération synthétique via LLM (DeepSeek-V4-Flash en local) :

| Méthode | Fables | Description |
|---------|--------|-------------|
| Réécritures | 1400 | Même morale, personnages/cadre différents |
| Synthétiques | 800 | Fables entièrement nouvelles sur thèmes variés |
| **Total généré** | **2169** | |
| **Total corpus Stage 3** | **3456** | Authentiques + générées (train: 3284 / val: 172) |

Le pipeline de préparation des données du Stage 3 est en quatre étapes :

1. **Téléchargement** (`src/prepare_fables.py`) — récupère le texte brut depuis Wikisource
2. **Annotation** (`src/annotate_fables.py`) — extrait la morale et génère une intention
   thématique via un LLM (API OpenAI-compatible). ✓ Fait (1287 fables annotées via DeepSeek-V4-Flash local)
3. **Génération** (`src/generate_fables.py`) — génère réécritures et fables synthétiques via LLM.
   Les thèmes, personnages et cadres sont extraits dynamiquement depuis les fables annotées
   (pas de listes statiques). Supporte l'exécution parallèle (`--workers`).
   ✓ Fait (1400 réécritures + 800 synthétiques via DeepSeek-V4-Flash local, 4×H100)
4. **Préparation** (`src/prepare_stage3.py`) — fusionne, normalise, mélange et découpe en
   train/val (95%/5%). ✓ Fait (3284 train / 172 val)

Format d'entraînement (JSONL) :
```json
{"titre": "Le Corbeau et le Renard", "texte": "Maître Corbeau...", "morale": "Apprenez que...", "intention": "la flatterie et la vanité"}
```

---

## Droits et licences

Toutes les données utilisées sont soit dans le **domaine public**, soit sous
**licence ouverte** compatible avec un usage d'entraînement.

| Source | Licence |
|--------|---------|
| FineWeb2 | ODC-BY |
| Project Gutenberg FR | Domaine public |
| Wikisource FR | CC BY-SA |
| Œuvres de La Fontaine | Domaine public |
| Œuvres de Florian | Domaine public |
| Œuvres de Houdar de La Motte | Domaine public |
| Œuvres de Coupey | Domaine public |
| Œuvres de Lachambeaudie | Domaine public |
| Œuvres de Viennet | Domaine public |
| Œuvres de Le Bailly | Domaine public |
---

## Infrastructure

L'entraînement est réalisé sur **3 GPUs NVIDIA H100 NVL** (94 Go chacun) en
parallélisme de données distribué (DDP), avec bf16 mixed precision.

---

## Utilisation

### Installation

```bash
pip install -r requirements.txt
```

### 0. Télécharger les données

```bash
# Stage 1 : FineWeb2 FR + Gutenberg FR
python3 -u -m src.download_data --output-dir data --stages 1 --fineweb2-docs 20000000

# Stage 2 : Wikisource FR
python3 -u -m src.download_data --output-dir data --stages 2

# Stage 3 : Fables depuis Wikisource
python3 -u -m src.prepare_fables --author all
```

### 1. Entraîner le tokenizer

```bash
python3 -m src.train_tokenizer \
    --files data/stage1/*.txt \
    --vocab-size 32768 \
    --output tokenizer
```

### 2. Préparer les données

```bash
# Stage 1 — Pré-entraînement (~4.5B tokens)
python3 -u -m src.prepare_data \
    --input-files data/stage1/*.txt \
    --tokenizer-path tokenizer \
    --output-dir data/pretrain \
    --shard-size 100000000 \
    --val-ratio 0.02

# Stage 2 — Continued pre-training (~1B tokens)
python3 -u -m src.prepare_data \
    --input-files data/stage1/gutenberg_fr.txt data/stage2/wikisource_fr.txt \
    --tokenizer-path tokenizer \
    --output-dir data/stage2 \
    --shard-size 100000000 \
    --val-ratio 0.02
```

### 3. Annoter les fables (Stage 3)

Ajoute la morale et l'intention à chaque fable via un LLM :

```bash
# Avec un modèle local (DeepSeek-V4-Flash via vLLM)
python3 -u -m src.annotate_fables \
    --base-url http://localhost:8000/v1 \
    --model deepseek-ai/DeepSeek-V4-Flash

# Avec l'API OpenAI
python3 -u -m src.annotate_fables \
    --api-key $OPENAI_API_KEY \
    --model gpt-4o-mini
```

### 4. Augmenter le corpus (Stage 3)

Génère des variations et des fables synthétiques via un LLM.
Les thèmes, personnages et cadres sont extraits dynamiquement depuis les fables annotées :

```bash
# Avec un modèle local (DeepSeek-V4-Flash, génération parallèle)
python3 -u -m src.generate_fables \
    --mode rewrite --count 1400 --workers 16 \
    --base-url http://localhost:8000/v1 --model deepseek-ai/DeepSeek-V4-Flash

python3 -u -m src.generate_fables \
    --mode synthetic --count 800 --workers 16 \
    --base-url http://localhost:8000/v1 --model deepseek-ai/DeepSeek-V4-Flash

# Avec l'API OpenAI
python3 -u -m src.generate_fables \
    --mode all --count 2200 \
    --api-key $OPENAI_API_KEY --model gpt-4o-mini
```

### 5. Lancer l'entraînement

```bash
# Stage 1 — Pré-entraînement (3 GPUs)
python3 -u -m src.train \
    --stage 1 \
    --data-dir data/pretrain \
    --gpus 0,2,3 \
    --batch-size 8 \
    --grad-accum 4 \
    --max-steps 100000 \
    --lr 3e-4 \
    --eval-interval 1000 \
    --eval-steps 50 \
    --wandb-project fabulist \
    2>&1 | tee logs/train_stage1.log

# Stage 2 — Continued pre-training (depuis best.pt du stage 1)
python3 -u -m src.train \
    --stage 2 \
    --data-dir data/stage2 \
    --gpus 0,2,3 \
    --batch-size 8 \
    --grad-accum 4 \
    --max-steps 20000 \
    --lr 5e-5 \
    --warmup-steps 500 \
    --resume checkpoints/best.pt \
    --wandb-project fabulist \
    2>&1 | tee logs/train_stage2.log

# Stage 3 — Fine-tuning fables
python3 -u -m src.train \
    --stage 3 \
    --data-dir data/stage3 \
    --gpus 0 \
    --batch-size 4 \
    --max-steps 5000 \
    --lr 1e-4 \
    --resume checkpoints/best.pt
```

### 6. Générer une fable

```bash
# Avec titre seul
python3 -m src.inference \
    --checkpoint checkpoints/final.pt \
    --tokenizer-path tokenizer \
    --titre "Le Loup et l'Agneau"

# Avec titre et intention
python3 -m src.inference \
    --checkpoint checkpoints/final.pt \
    --tokenizer-path tokenizer \
    --titre "Le Chat et la Souris" \
    --intention "Un chat rusé piège une souris trop confiante"
```

Options de génération : `--temperature`, `--top-k`, `--top-p`, `--max-tokens`.

---

## Suivi du projet

- 📺 **YouTube** — série de vidéos documentant chaque étape du projet
- 🤗 **HuggingFace** — poids du modèle et datasets (publiés à l'issue de l'entraînement)
- 💻 **GitHub** — intégralité du code en open source

---

## Statut

> 🚧 **Projet en cours de développement.**
> Les stages 1 et 2 sont terminés. Le stage 3 (fine-tuning fables) est en cours :
> - ✓ Téléchargement des fables authentiques (1287 fables)
> - ✓ Annotation via DeepSeek-V4-Flash local (morale + intention)
> - ✓ Génération synthétique : 1400 réécritures + 800 synthétiques (DeepSeek-V4-Flash, 4×H100, parallélisé)
> - ✓ Préparation train/val : 3284 train + 172 val
> - ○ Fine-tuning à venir

---

## Licence

Code distribué sous licence **Apache 2.0**.
Les poids du modèle seront distribués sous la même licence.
Les données d'entraînement restent soumises à leurs licences respectives.
