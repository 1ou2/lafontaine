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

## Architecture cible

Le modèle sera un **Transformer decoder-only** de type LLaMA, avec les améliorations
modernes standard (RoPE, RMSNorm, SwiGLU, Grouped Query Attention).

La taille cible est de l'ordre de **500 millions de paramètres** — suffisamment grand
pour capturer la richesse stylistique du français classique, suffisamment petit pour
être entraîné par une seule personne sur un budget raisonnable.

Un **tokenizer BPE** sera entraîné spécifiquement sur du texte français, avec des tokens
spéciaux dédiés à la structure des fables (titre, corps, morale).

---

## Données d'entraînement

L'entraînement est divisé en trois stages progressifs, chacun avec un objectif précis.
La spécification complète des données est disponible dans [DATASET.md](DATASET.md).

### Stage 1 — Pré-entraînement général

L'objectif de ce stage est d'apprendre au modèle le français dans toute sa généralité :
grammaire, vocabulaire, syntaxe, structures de phrases.

Les données sont issues de sources web filtrées et de haute qualité :

- **FineWeb2 (sous-ensemble français)** — corpus web filtré et dédupliqué,
  produit par HuggingFace. Source principale du pré-entraînement.
- **Project Gutenberg (français)** — littérature française du domaine public.
  Apporte une dimension littéraire absente des corpus web.
- **Wikisource FR** — textes classiques numérisés sous licence ouverte.
  Contient directement les œuvres de La Fontaine, Molière, Racine, et d'autres
  auteurs du XVIIe et XVIIIe siècle.
- **Gallica (BnF)** — archives numérisées de la Bibliothèque nationale de France,
  dans le domaine public.

### Stage 2 — Continued Pre-training littéraire

L'objectif de ce stage est de faire basculer la distribution du modèle vers le
français littéraire classique. Il s'agit d'une étape de transition entre le français
général du Stage 1 et le style très spécifique de La Fontaine du Stage 3.

Les données sont un sous-ensemble filtré des sources du Stage 1, centré sur :

- La poésie et le théâtre en vers (XVIIe — XIXe siècle)
- Les auteurs de la période classique française : Molière, Racine, Corneille, Boileau,
  Perrault, Voltaire, Florian
- Les fabulistes contemporains ou postérieurs à La Fontaine : Florian, Benserade

### Stage 3 — Fine-tuning fables

L'objectif de ce stage est de spécialiser le modèle sur la génération de fables,
dans le style précis de La Fontaine.

Les données comprennent :

- **Les Fables de La Fontaine** (Livres I à XII) — le corpus cible principal,
  intégralement dans le domaine public
- **Les Contes et Nouvelles de La Fontaine** — même auteur, données supplémentaires
- **Les Fables de Florian** — imitateur direct de La Fontaine, même structure,
  même époque
- **Les Fables d'Ésope et de Phèdre** (traductions françaises du domaine public) —
  référence structurelle du genre
- **Fables synthétiques** — fables générées par GPT-4 dans le style de La Fontaine,
  utilisées comme augmentation de données pour compenser la taille limitée du corpus
  original

---

## Droits et licences

Toutes les données utilisées dans ce projet sont soit dans le **domaine public**,
soit sous **licence ouverte** compatible avec un usage d'entraînement.

| Source | Licence |
|--------|---------|
| FineWeb2 | ODC-BY |
| Project Gutenberg FR | Domaine public |
| Wikisource FR | CC BY-SA |
| Gallica BnF | Domaine public |
| Œuvres de La Fontaine | Domaine public |
| Œuvres de Florian | Domaine public |
| Fables synthétiques (GPT-4) | OpenAI ToS |

L'utilisation de GPT-4 pour la génération de données synthétiques est conforme
aux conditions d'utilisation d'OpenAI en vigueur. Cette pratique est explicitement
mentionnée ici et sera documentée dans la vidéo YouTube associée.

---

## Infrastructure d'entraînement

L'entraînement sera réalisé sur **3 GPUs NVIDIA H100** en parallélisme de données
distribué (DDP). La durée totale d'entraînement est estimée à environ 80 heures.

---

## Utilisation

### Installation

```bash
pip install -r requirements.txt
```

### 0. Télécharger les données

Télécharge les corpus depuis HuggingFace (FineWeb2 FR en streaming, Gutenberg FR, fables de La Fontaine) :

```bash
python3 -u -m src.download_data --output-dir data --fineweb2-docs 20000000
```

Options :
- `--stages 1,3` : stages à télécharger (le stage 2 réutilise un sous-ensemble filtré du stage 1)
- `--fineweb2-docs N` : nombre de documents FineWeb2 à télécharger (défaut : 20M)

### 1. Entraîner le tokenizer

Entraîne un tokenizer BPE sur les corpus téléchargés :

```bash
python3 -m src.train_tokenizer \
    --files data/stage1/*.txt \
    --vocab-size 32768 \
    --output tokenizer
```

### 2. Préparer les données de pré-entraînement

Tokenise les fichiers texte en shards binaires optimisés pour le chargement.
Utilise `encode_batch()` (parallélisme Rust via `tokenizers`) pour un débit élevé.
Les données sont séparées en train/val avec un ratio configurable :

```bash
python3 -u -m src.prepare_data \
    --input-files data/stage1/*.txt \
    --tokenizer-path tokenizer \
    --output-dir data/pretrain \
    --shard-size 100000000 \
    --val-ratio 0.02
```

Les shards de validation sont écrits dans `data/pretrain/val/` et les shards
d'entraînement dans `data/pretrain/train/`.

### 3. Lancer l'entraînement

Le flag `--gpus` accepte une liste de GPU ids séparés par des virgules (1, 2, 3 ou 4 GPUs).
L'entraînement utilise DDP (Distributed Data Parallel) avec bf16 mixed precision.
Le meilleur checkpoint (val_loss) est sauvé dans `checkpoints/best.pt`.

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

# Stage 2 — Continued pre-training littéraire
python3 -u -m src.train \
    --stage 2 \
    --data-dir data/literary \
    --gpus 0,2,3 \
    --resume checkpoints/best.pt

# Stage 3 — Fine-tuning fables (données JSONL)
python3 -u -m src.train \
    --stage 3 \
    --data-dir data/fables \
    --gpus 0 \
    --batch-size 4 \
    --max-steps 5000 \
    --lr 1e-4 \
    --resume checkpoints/best.pt
```

Pour le Stage 3, les données doivent être au format JSONL (`data/fables/fables.jsonl`) :

```json
{"titre": "Le Corbeau et le Renard", "fable": "Maître Corbeau...", "morale": "Apprenez que...", "intention": "Un corbeau vaniteux..."}
```

Le champ `intention` est optionnel.

### 4. Générer une fable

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

Ce projet est documenté publiquement :

- 📺 **YouTube** : la série de vidéos documente chaque étape du projet,
  des choix d'architecture à l'évaluation finale
- 🤗 **HuggingFace** : les poids du modèle et les datasets seront publiés
  à l'issue de l'entraînement
- 💻 **GitHub** : l'intégralité du code est open source

---

## Statut

> 🚧 **Ce projet est en cours de développement.**
> Le code d'entraînement et d'inférence est fonctionnel.
> Les données et les poids du modèle seront publiés à l'issue de l'entraînement.

---

## Licence

Le code de ce projet sera distribué sous licence **Apache 2.0**.
Les poids du modèle seront distribués sous la même licence.
Les données d'entraînement restent soumises à leurs licences respectives.
