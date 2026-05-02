# Architecture — Petit Fabuliste

## Vue d'ensemble

Le modèle est un **Transformer decoder-only** de type LLaMA, totalisant environ
**554 millions de paramètres**. Ce budget est choisi pour maximiser la capacité
expressive tout en restant entraînable sur 3 H100 en un temps raisonnable (~80h).

La contrainte fondamentale est que le modèle doit rester **sous 1 milliard de paramètres**.

---

## Hyperparamètres du modèle

| Paramètre | Valeur |
|-----------|--------|
| `d_model` | 1024 |
| `n_layers` | 32 |
| `n_heads` | 8 |
| `n_kv_heads` | 2 |
| `head_dim` | 128 |
| `d_ff` | 4096 |
| `vocab_size` | 32 768 |
| `max_seq_len` | 2048 |
| `params total` | ~554M |

> Toutes les dimensions matricielles (`d_model`, `head_dim`, `d_ff`, `vocab_size`,
> `max_seq_len`) sont des **puissances de 2**, garantissant une utilisation optimale
> des tensor cores NVIDIA (alignement mémoire, tiling efficace).

---

## Choix architecturaux et justifications

### Decoder-only (autorégressif)

L'architecture decoder-only est le standard pour la génération de texte. Pour une
tâche de génération créative comme les fables, elle est le choix naturel : le modèle
génère token par token, ce qui lui permet de maintenir la cohérence narrative, le
rythme et les rimes tout au long de la séquence.

### Grouped Query Attention (GQA)

Le modèle utilise 8 têtes d'attention pour les queries, mais seulement **2 têtes
pour les keys et values** (ratio 4:1). Chaque groupe de 4 têtes de query partage
une seule tête K/V.

**Justification** : GQA réduit significativement la mémoire du KV-cache à l'inférence
(÷4 par rapport à MHA) sans dégradation mesurable de la qualité pour des modèles de
cette taille. Cela permet un batch size plus grand pendant l'entraînement et une
inférence plus rapide en production. Le ratio 4:1 maintient toutes les dimensions
impliquées comme puissances de 2 (8 têtes Q, 2 têtes KV).

### RoPE (Rotary Position Embeddings)

Les positions sont encodées via RoPE avec θ = 10 000, appliqué aux projections Q et K.

**Justification** : RoPE offre une meilleure extrapolation aux longueurs non vues
que les embeddings positionnels appris, et encode naturellement les distances relatives
entre tokens — ce qui est utile pour capturer la structure rythmique des vers.

### RMSNorm (pré-normalisation)

RMSNorm est appliqué **avant** chaque sous-couche (attention et MLP), avec ε = 1e-5.
Un RMSNorm final est appliqué avant la tête de projection.

**Justification** : RMSNorm est plus rapide que LayerNorm (pas de calcul de moyenne)
et la pré-normalisation stabilise l'entraînement des transformers profonds sans
warmup complexe.

### SwiGLU MLP

Chaque couche MLP utilise l'activation SwiGLU :

```
MLP(x) = (Swish(x · W_gate) ⊙ (x · W_up)) · W_down
```

Avec `d_ff = 4096 = 4 × d_model` (puissance de 2).

**Justification** : SwiGLU surpasse systématiquement ReLU et GELU sur les benchmarks
de language modeling à budget de paramètres équivalent. Le facteur 4× est légèrement
plus généreux que le facteur 8/3 traditionnellement utilisé pour compenser la troisième
matrice, mais le surplus de capacité est bienvenu pour un modèle spécialisé en poésie.
Le choix de 4096 (puissance de 2) maximise le throughput des tensor cores.

### Pas de biais (bias-free)

Aucun biais n'est utilisé dans les projections linéaires (attention et MLP).

**Justification** : Supprimer les biais simplifie le modèle, réduit marginalement
le nombre de paramètres, et n'affecte pas la performance pour les transformers
modernes. Cela simplifie aussi l'implémentation de techniques comme le tensor
parallelism.

### Embeddings non liés (untied)

La matrice d'embedding d'entrée et la tête de projection LM sont **distinctes**
(non partagées).

**Justification** : Pour un modèle spécialisé dont la distribution de sortie
(français littéraire/poétique) diffère significativement de la distribution
d'entrée (français général au pré-entraînement), des embeddings non liés
permettent à la tête de sortie de se spécialiser indépendamment. Le surcoût
en paramètres (~33.6M) est acceptable sur un budget de 554M.

---

## Tokenizer

| Paramètre | Valeur |
|-----------|--------|
| Algorithme | BPE (Byte-Pair Encoding) |
| Vocabulaire | 32 768 tokens |
| Normalisation | NFC unicode normalization |
| Pré-tokenisation | Regex-based (style GPT-4) |
| Décodeur | ByteFallback (gestion correcte des caractères multi-octets) |
| Corpus d'entraînement | Échantillon de FineWeb2 FR + Gutenberg FR |
| Tokens spéciaux | `<\|bos\|>`, `<\|eos\|>`, `<\|pad\|>`, `<\|titre\|>`, `<\|intention\|>`, `<\|fable\|>`, `<\|morale\|>` |
| Encodage parallèle | `encode_batch()` via le backend Rust (rayon) de HuggingFace `tokenizers` |

### Justifications

- **32K tokens** : compromis entre compression (tokens/mot) et taille de la matrice
  d'embedding. Pour un modèle sous 1B entraîné exclusivement en français, un
  vocabulaire plus grand (64K+) gaspillerait des paramètres sur des tokens rares.
- **BPE** : standard, bien compris, bonnes performances sur le français.
- **Pré-tokenisation regex** : sépare la ponctuation, les chiffres et les espaces
  avant BPE, ce qui améliore la tokenisation de la poésie (ponctuation fréquente,
  apostrophes, césures).
- **Tokens structurels** (`<|titre|>`, `<|intention|>`, `<|fable|>`, `<|morale|>`) :
  permettent au modèle d'apprendre explicitement la structure d'une fable sans
  ambiguïté. Facilitent aussi le contrôle à l'inférence (génération guidée par
  structure). Le token `<|intention|>` est optionnel et permet de conditionner la
  génération sur un résumé narratif de la fable souhaitée.

---

## Longueur de contexte

La fenêtre de contexte est fixée à **2048 tokens**.

**Justification** : les fables de La Fontaine les plus longues (Le Paysan du Danube,
Les Animaux malades de la Peste) dépassent rarement 800 tokens une fois tokenisées.
2048 tokens offrent une marge confortable pour :
- Le prompt de conditionnement (titre, thème)
- La fable complète (corps + morale)
- Des cas de génération multi-fables en contexte (few-shot)

Une fenêtre plus longue (4096+) augmenterait le coût quadratique de l'attention
sans bénéfice pour la tâche cible.

---

## Décompte des paramètres

| Composant | Paramètres |
|-----------|-----------|
| Embedding d'entrée | 32 768 × 1 024 = 33.6M |
| Attention (×32) | (1 024² + 2 × 1 024 × 256 + 1 024²) × 32 = 83.9M |
| MLP SwiGLU (×32) | (3 × 1 024 × 4 096) × 32 = 402.7M |
| RMSNorm (×65) | 65 × 1 024 = 66.6K |
| Tête LM (untied) | 32 768 × 1 024 = 33.6M |
| **Total** | **~554M** |

---

## Considérations d'entraînement

### Précision

- **bf16 mixed precision** : le forward et le backward sont en bfloat16, les master
  weights et l'optimizer state restent en fp32.
- **Mémoire estimée** : ~554M × 2 bytes (bf16) + optimizer (AdamW : 2 × fp32 copies)
  ≈ 1.1GB (model) + 4.4GB (optimizer) = ~5.5GB par GPU avant activations.

### Parallélisme

- **DDP (Distributed Data Parallel)** sur 3 H100 (GPUs 0, 2, 3) : chaque GPU maintient
  une copie complète du modèle. Suffisant pour un modèle de 554M.
- **Gradient accumulation** : 4 steps, pour un batch size effectif de
  8 × 4 × 3 = 96 séquences × 2048 tokens = **196 608 tokens/step**.
- Pas besoin de tensor parallelism ou pipeline parallelism à cette échelle.

### Optimizer

- **AdamW** (fused) : β₁ = 0.9, β₂ = 0.95, ε = 1e-8
- **Weight decay** : 0.1 (appliqué uniquement aux matrices de poids, pas aux normes
  ni aux biais)

### Scheduler

- **Warmup cosine decay** : warmup linéaire sur les premiers 2000 steps, puis
  décroissance cosinus jusqu'à 10% du learning rate initial.
- **Learning rate** : 3e-4 (peak).
- **Gradient clipping** : max_norm = 1.0

### Évaluation et checkpoints

- **Évaluation** toutes les 1000 steps sur 50 batches du split de validation
  (2% des données, routées de manière déterministe par hash MD5).
- **Meilleur checkpoint** (`checkpoints/best.pt`) sauvegardé automatiquement
  quand la val_loss s'améliore.
- **Checkpoints périodiques** toutes les 1000 steps (`checkpoints/step_XXXXX.pt`).
- **Génération d'exemples** toutes les 500 steps (4 prompts de test) pour
  monitoring qualitatif, loggés dans `logs/generations_stage1.jsonl`.

### Régularisation

- **Dropout** : 0.0 (non utilisé — le volume de données au Stage 1 est suffisant pour
  éviter l'overfitting, et le dropout est contre-productif avec les architectures
  modernes à cette échelle)

### Throughput observé

- **~169 000 tokens/s** sur 3× H100 NVL en DDP bf16
- **~1.16s/step** (batch_size=8, grad_accum=4)
- **Estimation durée totale Stage 1** : ~33h pour 100K steps (~1 epoch sur 20M docs)

---

## Format de génération

À l'inférence, le modèle reçoit un prompt structuré et génère une fable complète.
Le champ `<|intention|>` est **optionnel** : s'il est présent, il conditionne le
modèle sur un résumé narratif de la fable souhaitée.

### Avec titre uniquement

```
<|bos|><|titre|>Le Corbeau et le Renard<|fable|>
Maître Corbeau, sur un arbre perché,
Tenait en son bec un fromage.
[...]
<|morale|>
Apprenez que tout flatteur
Vit aux dépens de celui qui l'écoute.
<|eos|>
```

### Avec titre et intention

```
<|bos|><|titre|>Le Corbeau et le Renard<|intention|>Un corbeau vaniteux se fait voler son fromage par un renard flatteur<|fable|>
Maître Corbeau, sur un arbre perché,
Tenait en son bec un fromage.
[...]
<|morale|>
Apprenez que tout flatteur
Vit aux dépens de celui qui l'écoute.
<|eos|>
```

Pendant l'entraînement (Stage 3), les exemples sont formatés avec l'intention
présente dans une proportion des cas (~50%) afin que le modèle apprenne à
générer correctement dans les deux configurations. Les intentions sont extraites
automatiquement des fables existantes (résumé en une phrase) ou fournies dans
les métadonnées des fables synthétiques.

Ce format permet un contrôle précis de la génération et une évaluation automatisée
(extraction de la morale, mesure de la longueur, détection de la structure).
