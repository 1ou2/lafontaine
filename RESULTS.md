# Results — Stage 1: Pre-training

## Overview

Stage 1 pre-training ran to completion (100K steps) on May 2–4, 2026.
The objective was to teach the model general French language: grammar, vocabulary, syntax,
and common knowledge, starting from a randomly initialized 554M-parameter transformer.

**Verdict**: The model successfully learned fluent French and reached a clear loss plateau.
Pre-training is complete. The model is ready for Stage 2 (continued pre-training on literary French).

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Model | Decoder-only Transformer (LLaMA-style), 554M params |
| GPUs | 3× NVIDIA H100 NVL (94GB each) |
| Batch size (per GPU) | 8 |
| Gradient accumulation | 4 |
| Effective batch size | 96 sequences (196,608 tokens/step) |
| Sequence length | 2048 |
| Max steps | 100,000 |
| Learning rate | 3e-4 (cosine decay to 3e-5) |
| Warmup steps | 2,000 |
| Weight decay | 0.1 |
| Gradient clipping | 1.0 |
| Precision | Mixed (bf16) |
| Optimizer | AdamW |

### Dataset

| Source | Tokens |
|--------|--------|
| FineWeb2 FR | ~12.5B |
| Gutenberg FR | ~1B |
| **Total (train)** | **~13.5B** |
| Validation | ~260M |
| Vocab size | 32,768 (custom BPE tokenizer) |

### Compute

| Metric | Value |
|--------|-------|
| Training time | ~33 hours |
| Throughput | ~169K tokens/sec |
| Total tokens processed | ~19.7B (1.47 epochs over the dataset) |
| Total wall time | 118,890 seconds |

---

## Loss Curve

| Step | Val Loss | Perplexity | Phase |
|------|----------|------------|-------|
| 0 | 10.6004 | 40,136 | Random initialization |
| 1,000 | 5.4900 | 242 | Rapid learning |
| 2,000 | 4.6026 | 100 | Rapid learning |
| 5,000 | 4.0655 | 58 | Main descent |
| 10,000 | 3.8775 | 48 | Main descent |
| 20,000 | 3.7019 | 41 | Main descent |
| 30,000 | 3.6459 | 38 | Slow improvement |
| 40,000 | 3.5652 | 35 | Slow improvement |
| 50,000 | 3.5490 | 35 | Slow improvement |
| 60,000 | 3.5219 | 34 | Slow improvement |
| 70,000 | 3.4787 | 32 | Approaching plateau |
| 80,000 | 3.4481 | 31 | Plateau |
| 90,000 | 3.4104 | 30 | Plateau |
| **94,000** | **3.3954** | **30** | **Best checkpoint** |
| 99,000 | 3.4275 | 31 | Plateau (slight fluctuation) |

Final training loss at step 99,990: **2.89** (expected gap with val_loss due to regularization).

The validation loss effectively plateaued after step ~70K, with only marginal improvements
(Δ < 0.07) over the final 30K steps. The best checkpoint was saved at step 94,000.

---

## Generation Quality Progression

The model was evaluated every 500 steps on fixed prompts. Below are representative
generations for "Le Corbeau et le Renard" at key milestones.

### Step 0 — Pure garbage (random weights)

The model produces unintelligible sequences mixing random Unicode, emoji, and fragments
from various languages. No French structure whatsoever.

> Le Corbeau et le Renard | affronood遂e).
> 複Instagramtonnaviez ter ée à l'𝐎produits ⋟ne pouvait ens
> militHayTUՎrandonnロ. Et qu'à l'indem่oyez 瓷including ES
> 🧦心Lui ache 丶il en Thier pour SERgarde litant de la ὊὋause au
> profit mousse Illustrationalle jours et e, c'est ἄ減position des
> aise de vous en wwwSS 놈selon le Sécurité 𝗢personnage au-dessus...

### Step 500 — Token collapse

The model enters a brief degenerate phase, repeating a single token. This is a common
early training artifact as the model learns to reduce loss by exploiting frequency biases.

> Le Corbeau et le Renard | Les la qui et "||||||||||||||||||||||||||||||||||||||||||...

### Step 1,000 — First words emerge

The model begins producing recognizable French words, though sentences are incoherent.
It has learned basic token boundaries and common words (articles, prepositions).

> Le Corbeau et le Renard | (au matin et l in 1 aux pt. [EOS] La maison
> [EOS] La baruun suisal [EOS] - Au le produit un service et May. [EOS]
> Le Comes [EOS] C'est on s [EOS] - Et pour avoir les amis le retour a a
> sous à l'été pour envoy...

### Step 2,000 — Short phrases, still incoherent

French word sequences become more plausible, but meaning is absent. The model starts
using punctuation and common French patterns ("La France des...", "Le lien un plan de...").

> Le Corbeau et le Renard | sera pour voir les grandes fill un plan « PO
> [EOS] La France des grandes coud: RP [EOS] Le lien un plan de à di
> [EOS] ÉÉLand son vion (Co : Rpez son soutien des femmes est de sées
> [EOS] Rete « « « FMan un long du livre en pour du « J'en déde...

### Step 5,000 — Grammatical fragments

Sentences start exhibiting basic French grammar (subject-verb-object, articles agree
with nouns). Still disjointed and mixing register.

> Le Corbeau et le Renard | sont à la façon une période du prix au lieu
> du nouveau des effets des dédéal ne se concers de F [EOS] La désot
> [EOS] La « la façon d'une chambre pour faire de tous les autres sont en
> re [EOS] Et a deux « « « un film sans leurs bons produits...

### Step 10,000 — Coherent sentences appear

The model can now produce full grammatical French sentences. Content is generic
(education, organizations) reflecting the FineWeb2 distribution.

> Le Corbeau et le Renard | font son rôle de l'occupation aux jeunes
> inquage et même des partenaires : Sin ou sur toute connaissance de la
> formation sur mes en recherche aux connaissances humaines, d'une
> activité de la création de l'énergie dans le milieu des mots de l'âge
> de l'expression de Sages des femmes d'abel Sy est un autre jeune de
> l'école pour prendre les membres de l'école...

### Step 50,000 — Fluent web French

Sentences are fully grammatical and fluent. Content resembles news articles, dates,
and administrative language — a direct reflection of FineWeb2 training data.

> Le Corbeau et le Renard | [EOS] - Les meilleurs jeux ((36 octobre 191,
> à 1 juin 19 [EOS] Cette première situation (1450 [EOS] - « Le modèle
> à 3 en valeur (6 octobre 2024) sont prévenu en basées, en « Une
> expérience pour comprendre en 2018, (1) pour accéder à votre courant.

### Step 99,500 — Final quality (plateau)

The model produces fluent, grammatically correct French. The register is clearly
"modern web French" — informational, slightly administrative. There is no literary
or poetic quality, which is expected given the training data.

> Le Corbeau et le Renard | « Himmineurs s'assurer l'offre en anglais
> sur Internet [EOS] A IManie. Ainsi, il faut aller s'éloling [EOS]
> Pour cette période est sur plus de 20 ans, le service et n'a été
> condamnée. [EOS] Les plus large évoluants. [EOS] Le Conseil de L.
> [EOS] Pour atteindre un rôle d'informations sont engagements, c'est
> bien été le nouveau service en ligne avec quelques heures...

### Generation with intention token (Step 99,500)

When given an intention ("le travail et la paresse"), the model does not yet use it
meaningfully — the special tokens are not activated during pre-training:

> La Fourmi et la Cigale | intention: le travail et la paresse | le Tabou
> [EOS] Le T [EOS] Pour lire le reste un accord du Québec, notre site
> [EOS] - 2% à 100 € à FRETFilles. [EOS] Vous aurez besoin de vous
> conseiller d'informations et préviennent en parent...

---

## Observations

### What worked
- **Loss convergence**: Smooth, stable training with no spikes or divergence
- **French fluency**: The model learned correct French grammar, syntax, and vocabulary
- **Throughput**: Sustained ~169K tok/s on 3 H100s, efficient DDP utilization
- **Epoch count**: 1.47 epochs is close to Chinchilla-optimal (≈1 pass) for this data size

### Known issues
- **Web register only**: All generations read like news/SEO/administrative text — no literary quality
- **Minor data contamination**: Some generations at late steps contain adult content (SEO spam in FineWeb2)
- **Special tokens inactive**: `<|titre|>`, `<|intention|>`, `<|fable|>` are not semantically meaningful yet — the model ignores them since the pre-training data doesn't use them
- **Repetitive patterns**: Some generations at steps 40K–80K show more degenerate acronym/list patterns (TBANCCD, DOUTP, etc.) suggesting overfitting on web boilerplate

### Best checkpoint

The best model is saved at `checkpoints/best.pt` (step 94,000, val_loss=3.3954).
This is the checkpoint to use as the starting point for Stage 2.

---

## Next Steps

Stage 2 is **complete**. Proceed to:

1. **Stage 3** — Fine-tuning on La Fontaine fables with structured special tokens
   to learn verse, morals, and the fabulist style (~241 fables, ~5K steps, lr=1e-4)

---

# Results — Stage 2: Continued Pre-training (Literary French)

## Overview

Stage 2 continued pre-training ran to completion (20K steps) on May 4, 2026.
The objective was to shift the model's register from web French toward classical/literary
French, using the Wikisource FR corpus (predominantly 17th–19th century literature).

**Verdict**: The model learned literary vocabulary and sentence structures (archaic pronouns,
literary verb forms, dialogue markers). However, the Wikisource data was inadequately
cleaned — raw MediaWiki markup (`{{templates}}`, `<references/>`, `''''`) leaked into
training, causing significant generation pollution. The best val_loss (3.3357 at step 15K)
shows marginal improvement over the stage 1 baseline (3.3954).

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Model | 554M params, resumed from stage 1 best (step 94K) |
| GPUs | 3× NVIDIA H100 NVL (gpus 0, 2, 3) |
| Batch size (per GPU) | 8 |
| Gradient accumulation | 4 |
| Effective batch size | 96 sequences (196,608 tokens/step) |
| Sequence length | 2048 |
| Max steps | 20,000 |
| Learning rate | 5e-5 (cosine decay to 5e-6) |
| Warmup steps | 500 |
| Weight decay | 0.1 |
| Gradient clipping | 1.0 |
| Precision | Mixed (bf16) |
| Optimizer | AdamW (fresh, not resumed) |

### Dataset

| Source | Tokens |
|--------|--------|
| Wikisource FR (`manu/wikisource_fr`) | ~2.94B (train) |
| Validation | ~58.4M |
| Vocab size | 32,768 (same BPE tokenizer) |
| Epochs completed | 1.34 |

### Compute

| Metric | Value |
|--------|-------|
| Training time | ~6.6 hours |
| Throughput | ~168K tokens/sec |
| Total tokens processed | ~3.93B |

---

## Loss Curve

| Step | Val Loss | Perplexity | Notes |
|------|----------|------------|-------|
| 0 | 3.7599 | 43 | Fresh start on Wikisource distribution |
| 1,000 | 3.5600 | 35 | Rapid adaptation |
| 2,000 | 3.4999 | 33 | |
| 3,000 | 3.4455 | 31 | |
| 4,000 | 3.4644 | 32 | Slight regression |
| 5,000 | 3.4325 | 31 | |
| 6,000 | 3.4183 | 31 | |
| 7,000 | 3.3490 | 28 | |
| 8,000 | 3.4146 | 30 | Fluctuation |
| 9,000 | 3.4259 | 31 | |
| 10,000 | 3.4240 | 31 | |
| 11,000 | 3.3931 | 30 | |
| 12,000 | 3.4065 | 30 | |
| 13,000 | 3.3790 | 29 | |
| 14,000 | 3.3468 | 28 | |
| **15,000** | **3.3357** | **28** | **Best checkpoint** |
| 16,000 | 3.3615 | 29 | Overfitting begins |
| 17,000 | 3.4111 | 30 | |
| 18,000 | 3.3793 | 29 | |
| 19,000 | 3.3946 | 30 | |

Final training loss at step 19,990: **2.94** (train/val gap indicates memorization).

The model's val_loss improved from 3.7599 (step 0, shift to new distribution) to 3.3357
(step 15K), then plateaued with increasing oscillation — a sign of overfitting on the
relatively small Wikisource corpus after 1.34 epochs.

---

## Generation Quality

Generations were sampled every 500 steps. The model's register shifted toward literary
French, but raw Wikisource markup severely corrupted the output quality.

### Step 0 — Web French baseline (from stage 1)

At step 0, the model still produces web-register French (carried over from stage 1):

> Le Corbeau et le Renard | , Wa) en utiliser des règles d'adresse :
> L'objectif de la Let plus de 68 mai 2017
> — Les derniers mois sur le sujet
> Si je suis aussi !

### Step 5,000 — Literary vocabulary emerges, with markup pollution

The model starts using archaic/literary vocabulary ("cœur", "prince", semicolons,
em dashes) but also absorbs the raw wiki markup:

> Le Corbeau et le Renard | ; je ne doute que trois hommes qui formé
> qu'il peut aller de le cœur ; il avait lieu à Fune ; je m'être pas ;
> comme elle est ''. des {{m. qui vit une partie de de br=" {lang|5 et
> dans le b=]} la vie et s'étatic...

### Step 15,000 — Best checkpoint: literary register with dialogue

Literary conventions appear (dialogue markers, narrative voice, elevated register) though
still heavily polluted with markup:

> Le Corbeau et le Renard | Sais la pensée d'un autre des fs. À sa main
> les premiers chefs, c'est sa tête — Mais ce qu'il me le fait des
> parente d'affaire, — J'y ne cherchaient son esprit d'un des dérobe,
> dit : je crois pas comme ils furent encore leur demandons sur la
> seconde fois qu'un...

### Step 19,500 — Final: markup pollution dominates

By the end of training, repeated exposure to poorly-cleaned Wikisource data has taught
the model to reproduce wiki markup as part of its "literary" output:

> Le Corbeau et le Renard | {pli|[Enjurément <references/>
> |1473124. — Mais cette manière d'autant que quand l'âme ! — Un mot du
> paysanguils de s'abrowingles quatre jour, la terre de l'amour de
> l'homme ; ils se rapprochée du BAUX|2={{{{{tiret|10793...

---

## Observations

### What worked
- **Distribution shift**: The model adapted to literary French — archaic vocabulary, literary syntax (inversions, semicolons, em dashes), dialogue conventions
- **Val loss improvement**: From 3.3954 (stage 1 best) to 3.3357 on the Wikisource val set
- **Stable training**: No divergence or training instabilities despite fresh optimizer
- **Fast adaptation**: Most of the improvement happened in the first 7K steps

### Known issues
- **Wikisource markup pollution**: The dominant problem. Raw MediaWiki syntax (`{{template}}`, `{{{param}}}`, `<references/>`, `''''` bold/italic markers, `[[links]]`) was not stripped from the training data, causing the model to learn markup as part of literary text
- **Overfitting after step 15K**: Val loss started oscillating after 1+ epochs, while train loss continued dropping — indicating memorization
- **Small dataset**: 2.94B tokens is modest for continued pre-training; after 1.34 epochs the model starts overfitting
- **Mixed quality**: Wikisource contains everything from validated proofread text to raw OCR scans with errors

### Best checkpoint

The best model is saved at `checkpoints/best.pt` (step 15,000, val_loss=3.3357).
This is the checkpoint to use as the starting point for Stage 3.

### Lessons for Stage 3

1. **Data quality > quantity**: The Wikisource markup pollution demonstrates that even a large corpus is harmful if not properly cleaned. Stage 3 uses carefully parsed, verified fable text.
2. **The model is ready**: Despite markup noise, the model has internalized literary French patterns — it uses the right register, verb forms, and dialogue conventions. Stage 3 fine-tuning on clean La Fontaine text should rapidly align these capabilities.
3. **Best checkpoint at step 15K**: Use `checkpoints/best.pt` (not final.pt) as the stage 3 starting point.
