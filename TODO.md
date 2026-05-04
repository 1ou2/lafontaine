Gather all training results data

Read [](file:///opt/home/gabriel/dev/lafontaine/logs)

Read [](file:///opt/home/gabriel/dev/lafontaine/src)

Read [](file:///opt/home/gabriel/dev/lafontaine/logs/train_stage1.log#1-1), lines 1 to 150

Read [](file:///opt/home/gabriel/dev/lafontaine/src/train.py#1-1), lines 1 to 150

Read [](file:///opt/home/gabriel/dev/lafontaine/logs/train_stage2.log#1-1), lines 1 to 150

Read [](file:///opt/home/gabriel/dev/lafontaine/LOGS.md)

Read [](file:///opt/home/gabriel/dev/lafontaine/ARCHITECTURE.md#1-1), lines 1 to 200

Read [](file:///opt/home/gabriel/dev/lafontaine/src/config.py)

Ran terminal command:  wc -l /opt/home/gabriel/dev/lafontaine/logs/train_stage1.log /opt/home/gabriel/dev/lafontaine/logs/train_stage2.log

Read [](file:///opt/home/gabriel/dev/lafontaine/logs/train_stage1.log#10189-10189), lines 10189 to 10289

Read [](file:///opt/home/gabriel/dev/lafontaine/logs/train_stage2.log#1986-1986), lines 1986 to 2086

Read [](file:///opt/home/gabriel/dev/lafontaine/logs/generations_stage2.jsonl#1-1), lines 1 to 100

Read [](file:///opt/home/gabriel/dev/lafontaine/logs/generations_stage1.jsonl#1-1), lines 1 to 100

Ran terminal command:  grep -E "val_loss|New best|Saved checkpoint|Training complete" /opt/home/gabriel/dev/lafontaine/logs/train_stage1.log

Ran terminal command:  grep -E "val_loss|New best|Saved checkpoint|Training complete" /opt/home/gabriel/dev/lafontaine/logs/train_stage2.log

Read [](file:///opt/home/gabriel/.vscode-server/data/User/workspaceStorage/3f656cdc5ed72bbdf538ee9acd35c7a1/GitHub.copilot-chat/chat-session-resources/01c55e56-978d-4a32-a200-9295c4591404/toolu_bdrk_01WytRPsBYG6Ko8Vq7mU3A4c__vscode-1777875306099/content.txt#1-1), lines 1 to 200

Read [](file:///opt/home/gabriel/dev/lafontaine/RESULTS.md#1-1), lines 1 to 200

Read [](file:///opt/home/gabriel/.vscode-server/data/User/workspaceStorage/3f656cdc5ed72bbdf538ee9acd35c7a1/GitHub.copilot-chat/chat-session-resources/01c55e56-978d-4a32-a200-9295c4591404/toolu_bdrk_01WytRPsBYG6Ko8Vq7mU3A4c__vscode-1777875306099/content.txt#200-200), lines 200 to 220

Ran terminal command:  wc -l /opt/home/gabriel/dev/lafontaine/RESULTS.md

Read [](file:///opt/home/gabriel/dev/lafontaine/RESULTS.md#200-200), lines 200 to 367

Read [](file:///opt/home/gabriel/dev/lafontaine/LOGS.md)

Read [](file:///opt/home/gabriel/dev/lafontaine/LOGS.md#8-8), lines 8 to 8

Read [](file:///opt/home/gabriel/dev/lafontaine/src/config.py#1-1), lines 1 to 50

Read [](file:///opt/home/gabriel/dev/lafontaine/src/config.py#50-50), lines 50 to 63

Now let me look at the generation samples more closely to understand the wiki markup pollution issue: 

Ran terminal command:  cd /opt/home/gabriel/dev/lafontaine && python3 << 'EOF'
import json

# Stage 2 generations at best checkpoint (step 15000)
with open('logs/generations_stage2.jsonl') as f:
    entries = [json.loads(l) for l in f]

# Show a few samples at the best step
print("=== Stage 2 Best (Step 15000) ===\n")
for e in entries:
    if e['step'] == 15000:
        gen = e['generation']
        gen = gen.replace('<|bos|>', '').replace('<|titre|>', '').replace('<|fable|>', '\n').replace('<|eos|>', '').replace('<|morale|>', '\n[morale] ').replace('<|intention|>', '\n[intention] ')
        print(f"--- {e.get('titre', 'libre')} ---")
        print(gen[:500])
        print()
EOF

Ran terminal command:  cd /opt/home/gabriel/dev/lafontaine && python3 << 'EOF'
import json

# Check Stage 1 final generation quality
with open('logs/generations_stage1.jsonl') as f:
    entries = [json.loads(l) for l in f]

steps = sorted(set(e['step'] for e in entries))
print(f"Available steps: {steps}")
print()

# Show at step 99000 (final)
max_step = max(steps)
print(f"=== Stage 1 Step {max_step} ===\n")
for e in entries:
    if e['step'] == max_step:
        gen = e['generation']
        gen = gen.replace('<|bos|>', '').replace('<|titre|>', '').replace('<|fable|>', '\n').replace('<|eos|>', '').replace('<|morale|>', '\n[morale] ').replace('<|intention|>', '\n[intention] ')
        print(f"--- {e.get('titre', 'libre')} ---")
        print(gen[:400])
        print()
EOF

Ran terminal command:  cd /opt/home/gabriel/dev/lafontaine && python3 << 'EOF'
import json

# Check some mid-training Stage 1 samples for comparison (literary quality)
with open('logs/generations_stage1.jsonl') as f:
    entries = [json.loads(l) for l in f]

# Try step ~50K and ~80K
for step in [50000, 80000, 94000]:
    print(f"=== Stage 1 Step {step} ===")
    for e in entries:
        if e['step'] == step and e.get('titre') == 'Le Corbeau et le Renard':
            gen = e['generation']
            gen = gen.replace('<|bos|>', '').replace('<|titre|>', '').replace('<|fable|>', '\n').replace('<|eos|>', '').replace('<|morale|>', '\n[morale] ').replace('<|intention|>', '\n[intention] ')
            print(gen[:400])
            break
    print()
EOF

Ran terminal command:  cd /opt/home/gabriel/dev/lafontaine && python3 << 'EOF'
import json

# Check Stage 2 steps 5000 and 7000 (before and during best period)
with open('logs/generations_stage2.jsonl') as f:
    entries = [json.loads(l) for l in f]

for step in [500, 5000, 7000, 10000]:
    print(f"=== Stage 2 Step {step} ===")
    for e in entries:
        if e['step'] == step and 'libre' in str(e.get('titre', '')):
            gen = e['generation']
            gen = gen.replace('<|bos|>', '').replace('<|titre|>', '').replace('<|fable|>', '\n').replace('<|eos|>', '').replace('<|morale|>', '\n[morale] ').replace('<|intention|>', '\n[intention] ')
            print(gen[:400])
            break
    else:
        # Try any prompt
        for e in entries:
            if e['step'] == step:
                gen = e['generation']
                gen = gen.replace('<|bos|>', '').replace('<|titre|>', '').replace('<|fable|>', '\n').replace('<|eos|>', '').replace('<|morale|>', '\n[morale] ').replace('<|intention|>', '\n[intention] ')
                print(f"[{e.get('titre', '?')}] {gen[:400]}")
                break
    print()
EOF

Now I have a very clear picture of the issues. Let me also quickly check the data source sizes: 

Ran terminal command:  cd /opt/home/gabriel/dev/lafontaine && wc -c data/stage1/*.txt 2>/dev/null | tail -5 && echo "---" && ls -lh data/stage1/ 2>/dev/null | head -5

Ran terminal command:  cd /opt/home/gabriel/dev/lafontaine && python3 << 'EOF'
import os, glob
# Stage 2 data
shards = sorted(glob.glob('data/stage2/train/shard_*.bin'))
total = sum(os.path.getsize(f) for f in shards)
print(f"Stage 2 train: {len(shards)} shards, {total/1e9:.2f} GB, ~{total//2:,} tokens")

# Check what's in the stage 2 source data
import subprocess
result = subprocess.run(['ls', '-lh', 'data/stage2/'], capture_output=True, text=True)
print(result.stdout)

# Check data/stage1 source breakdown
for f in ['data/stage1/fineweb2_fr.txt', 'data/stage1/gutenberg_fr.txt']:
    size = os.path.getsize(f)
    print(f"{f}: {size/1e9:.1f} GB")
EOF

Ran terminal command:  cd /opt/home/gabriel/dev/lafontaine && head -c 2000 data/stage2/wikisource_fr.txt | cat -v | head -40

Ran terminal command:  cd /opt/home/gabriel/dev/lafontaine && grep -c '{{' data/stage2/wikisource_fr.txt && grep -c '<references' data/stage2/wikisource_fr.txt && grep -c "''''" data/stage2/wikisource_fr.txt

Ran terminal command:  cd /opt/home/gabriel/dev/lafontaine && python3 << 'EOF'
# Check total lines and estimate what fraction contains markup
import subprocess
total_lines = int(subprocess.check_output(['wc', '-l', 'data/stage2/wikisource_fr.txt']).split()[0])
print(f"Total lines in wikisource_fr.txt: {total_lines:,}")

# Sample some lines with markup to understand the extent
import random
random.seed(42)
markup_samples = []
with open('data/stage2/wikisource_fr.txt', 'r', errors='replace') as f:
    for i, line in enumerate(f):
        if '{{' in line or '<references' in line:
            if random.random() < 0.0001:
                markup_samples.append(line.strip()[:150])
        if len(markup_samples) >= 10:
            break

print(f"\nSample lines with markup:")
for s in markup_samples:
    print(f"  {s}")
EOF

I now have all the data I need for a comprehensive analysis. Let me write up the findings:

---

## Analyse des résultats — Stages 1 & 2

### Stage 1 — Pré-entraînement général

**Chiffres clés :**
- Val loss finale : **3.40** (best 3.3954 au step 94K), perplexité ~30
- Train loss : 2.89 → gap train/val de 0.5 nats (sain)
- Durée : 33h, 19.7B tokens traités (1.47 epochs)
- Throughput : ~169K tok/s sur 3×H100

**Diagnostic :**

Le modèle a bien appris le français grammatical, mais les générations au step 99K montrent un texte typique du **web SEO/administratif** — fragments commerciaux, dates, acronymes, listes. C'est attendu puisque FineWeb2 (62 Go) domine massivement Gutenberg (2.3 Go) dans un ratio **~28:1**. Le modèle est en pratique un modèle de « français web » en sortie de stage 1.

**Problèmes identifiés :**
1. **Déséquilibre des sources** — Gutenberg ne représente que 3.5% des données, il est noyé dans le web
2. **Contamination SEO** — le registre de langue appris est utilitaire, pas littéraire
3. **Trop de steps ?** — Le best est au step 94K mais le val loss stagne après step 70K (~0.06 nats de gain sur les 30K derniers steps). Le modèle sur-exploite des motifs web bas de gamme

---

### Stage 2 — Continued pre-training littéraire

**Chiffres clés :**
- Val loss : 3.76 → **3.34** (best step 15K), perplexité 28
- Train loss : 3.35 → 2.94
- Durée : 6.6h, 3.93B tokens (1.34 epochs)
- LR : 5e-5 peak → 5e-6 min

**Diagnostic :**

La perte val s'améliore de 3.76 → 3.34 (gain substantiel de 0.42 nats vs Stage 1 final), confirmant que le domain shift vers le littéraire fonctionne. **Mais** les générations révèlent un problème majeur :

**Le Wikisource data est massivement pollué par du balisage MediaWiki.**
- **4.5M occurrences** de `{{...}}` (templates)
- **2.3M occurrences** de `<references/>`  
- Des milliers de `''''` (gras wiki), `[[liens]]`, `{{{paramètres}}}`

Le modèle apprend fidèlement ces artéfacts et les génère dans ses textes. Au step 15K on voit des fragments littéraires intéressants (vocabulaire élevé, dialogues avec tirets, temps passé simple) **entremêlés** de bruit wiki (`{{sc|...}}`, `</>`).

**Overfitting visible :** après le step 15K (1+ epochs), le val loss remonte de 3.34 → 3.41 tandis que le train loss continue à descendre. Le modèle mémorise.

---

## Recommandations si reprise from scratch

### 1. Nettoyer le Wikisource (priorité critique)

Le problème n°1 est la pollution balisage. Avant tokenisation :

```
- Supprimer toutes les balises {{...}}, {{{...}}}, [[...]]
- Supprimer <references/>, <ref>...</ref>, <section...>
- Convertir '''' en rien, '' en rien (c'est du bold/italic wiki)
- Supprimer les lignes de navigation (◄ ► ↑) et métadonnées d'en-tête
- Supprimer les lignes de numéros de page seuls
```

C'est le seul changement qui aurait un impact transformatif sur la qualité du stage 2.

### 2. Rééquilibrer le stage 1

Le ratio FineWeb2:Gutenberg de 28:1 est trop déséquilibré. Options :

- **Upsampler Gutenberg ×5–10** (répéter le texte littéraire pour qu'il représente ~15-20% du mix)
- Ou **réduire FineWeb2 de moitié** (30 Go suffit à une perplexité correcte pour 554M params)
- Idéalement : ajouter d'autres sources littéraires dès le stage 1 (Wikisource nettoyé, théâtre classique)

### 3. Stage 2 : réduire les steps ou utiliser early stopping

20K steps avec 1.34 epochs → le modèle voit le dataset plus d'une fois et overfit. Recommandations :

- **Arrêter à ~12–15K steps** (0.8–1.0 epoch) selon le val loss
- Ou réduire le LR peak à **3e-5** pour freiner l'apprentissage une fois le plateau atteint
- Implémenter un vrai early stopping automatique (patience de 3–5 évaluations)

### 4. Stage 1 : warmup plus court, ou arrêter plus tôt

La val loss stagne à partir du step ~70K (1.0 epoch). Les 30K steps suivants n'apportent que 0.08 nats. Options :

- **Arrêter à ~75K steps** et économiser 8h de compute
- Ou augmenter le dataset (plus d'epochs = overfitting, plus de données = généralisation)
- Le min_lr_ratio de 0.1 (3e-5) est correct

### 5. Ajouter un stage intermédiaire « prose littéraire propre »

Au lieu de passer directement du web au littéraire brut Wikisource, insérer un stage avec du texte littéraire **propre** uniquement :

- Gutenberg FR (déjà propre, pas de balisage)
- Wikisource **nettoyé** (après le strip des balises)
- Sélection thématique : poésie, théâtre en vers, contes

Cela permettrait au modèle d'acquérir le registre littéraire sans le bruit.

### 6. Considérer un vocab_size plus petit

32 768 tokens est généreux pour un corpus de ~5B tokens utiles. Un vocabulaire de **16 384** serait :
- Plus rapide à saturer (chaque token vu plus souvent)
- Moins de paramètres dans l'embedding (économie de ~16M params)
- Potentiellement meilleur pour le français littéraire (tokens plus granulaires = meilleure morphologie)

Ce n'est pas critique mais vaut le test.

### 7. Augmenter le contexte (optionnel)

2048 tokens suffit pour les fables (rarement >500 tokens), mais le pre-training bénéficierait d'un contexte plus long pour capter les structures narratives. Un passage à **4096** doublerait le coût mémoire du KV-cache mais reste faisable sur H100.

---

### Résumé des priorités

| Priorité | Action | Impact estimé |
|----------|--------|---------------|
| **🔴 P0** | Nettoyer les données Wikisource | Élimine le bruit dans toutes les générations |
| **🟠 P1** | Upsampler Gutenberg ×5-10 au stage 1 | Registre moins « web » plus tôt |
| **🟠 P1** | Early stopping stage 2 (12-15K) | Évite l'overfitting |
| **🟡 P2** | Arrêter stage 1 à ~75K steps | Économise 8h de compute |
| **🟡 P2** | Stage intermédiaire prose propre | Transition plus douce |
| **⚪ P3** | Réduire vocab à 16K | Marginal mais propre |

Le point essentiel : le modèle **fonctionne**. L'architecture est bonne (gap train/val sain, convergence stable, pas d'instabilité). Le problème est uniquement dans les **données** — nettoyer le Wikisource et rééquilibrer le mix résoudrait 90% des problèmes observés.