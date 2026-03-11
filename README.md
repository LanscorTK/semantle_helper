# Semantle Helper (Gensim Embeddings)

Game URL: https://semantle.com/

A Semantle-focused helper that uses one approach only: **static word embeddings via `gensim`**.

[Semantle](https://semantle.com/) is a daily word-guessing game where you try to find a secret target word. After each guess, the game tells you how semantically similar your guess is to the target — measured by cosine similarity between word2vec embeddings. Higher similarity means you're closer. The top 1,000 most-similar words also get a numeric rank (1-999, with 999 being the closest non-answer word).

This helper uses the same type of word embeddings (Google News word2vec, 300-dimensional) to analyze your guesses and suggest what to try next. It combines a **baseline clue solver** with an **online machine learning model** that incrementally learns the target word's direction in embedding space from your guesses.

## Rank Convention Used Here

This helper follows the Semantle proximity direction you requested:

- Higher rank means closer to the answer.
- Ranked guesses are in `1-999`.
- `999` is the hottest non-answer guess.
- `1` is the weakest guess that still has a displayed rank.
- If similarity is `100`, you solved the puzzle.

## Features

- **Neighbor mode**: show top semantic neighbors for a word.
- **Clue mode**: combine Semantle clues (`word:rank`) and rank likely targets.
- **Play mode**: log guesses while playing and continuously suggest next guesses.
- **Online learner (ML)**: updates after each input and blends learned target estimates with clue-based ranking.
- **Negative-score repulsion**: very low/negative guesses actively push suggestions away from that direction.
- **Suggestion quality layer**: applies soft quality priors and lemma-family dedupe for cleaner top guesses.
- **Persistent invalid memory**: mark Semantle-rejected words once and keep them out of future suggestions.
- **Auto-status input**: `<word> <score>` works even when Semantle shows no rank.
- **Amend support**: correct typo/mistake in a recorded guess.
- **Flexible suggestions**: `suggest` defaults to 5, `suggest n` returns `n`.
- **Readable list view**: `list` prints a table/sheet view.

## Installation

```bash
pip install -r requirements.txt
```

Dependencies:

- `gensim`
- `numpy`
- `wordfreq`

## First-Run Model Download

Default model:

- `word2vec-google-news-300`

It is downloaded once by `gensim` and then cached locally.

Optional smaller model:

- `glove-wiki-gigaword-300`

Example:

```bash
python3 semantle_helper.py --gensim-model glove-wiki-gigaword-300 --word ocean
```

## Usage

### 1) Neighbor mode

```bash
python3 semantle_helper.py --word ocean --topk 10
```

### 2) Clue mode

Provide clues as `word:rank` where rank is `1-999` and higher is hotter:

```bash
python3 semantle_helper.py \
  --clue ocean:850 \
  --clue river:320 \
  --clue water:45 \
  --topk 10
```

### 3) Play mode

```bash
python3 semantle_helper.py --play
```

You will be asked for three daily score anchors:

- nearest non-answer score (rank `999`)
- 10th-nearest non-answer score (rank `990`)
- weakest ranked score (rank `1`)

Then use commands in `play>`:

- `<word> <score>`: record/update guess (status auto-inferred)
- `<word> <score> <rank>`: record/update with explicit numeric rank (`1-999`)
- `<word>`: show top 10 similar words
- `<word> 100`: mark solved and end play mode
- `amend <old_word> <new_word> <score> [rank]`: fix typo/mistake
- `suggest`: show 5 hybrid suggestions (clue solver + online learner)
- `suggest <n>`: show `n` hybrid suggestions
- `random`: show 5 random words (default)
- `random <n>`: show `n` random words
- `list`: show recorded guesses in table format
- `invalid <word>`: add word to persistent invalid-memory list
- `valid <word>`: remove word from invalid-memory list
- `invalids`: display current invalid-memory list
- `clear-invalids yes`: clear the invalid-memory list
- `remove <word>`: delete a recorded guess
- `help`: show commands
- `quit`: exit

### Play-mode anchor flags

```bash
python3 semantle_helper.py --play \
  --top999-score 52.31 \
  --top990-score 48.92 \
  --top1-score 36.80
```

Backward-compatible aliases are also accepted:

- `--top2-score` for `--top999-score`
- `--top10-score` for `--top990-score`
- `--top1000-score` for `--top1-score`

## Auto Status Rules (No Rank Shown)

When you enter `<word> <score>`:

- `far` if score `< 0`
- `cold` if score is `0-20`
- `tepid` if score `> 20`

These are converted into coarse rank constraints and combined with other clues.

## ML Approach — How It Works

The suggestion engine is a multi-stage pipeline that combines classical information retrieval with online Bayesian learning. Here is the full data flow:

```text
User guesses → Observation targets → Online RLS learner ──┐
                                                           ├→ Blend → Quality prior → Dedup → Suggestions
User guesses → Clue solver (rank-space loss) ─────────────┘
```

### 1. Clue Solver (Baseline)

The clue solver ranks all candidate words by how well they explain your observed clues. For each clue word, it knows the word's similarity to every candidate and the rank that Semantle reported.

**Key insight: rank-space loss.** Semantle's feedback is in rank space (position among ~50,000 words), not similarity space. Near the top of the distribution, thousands of words are packed into a tiny similarity range — a 0.01 similarity difference can mean 200+ rank positions. In the tail, that same 0.01 means almost nothing. The solver measures loss in **log-rank space**:

```text
loss = |log(1 + predicted_rank) - log(1 + observed_rank)|
```

This makes the loss proportional to rank error regardless of where in the distribution a candidate sits. Hotter clues (higher ranks) get more influence via a `1/log2(rank + 2)` weighting — a rank-900 clue is far more informative than a rank-50 clue.

### 2. Online Ridge Regression (Target Direction Learner)

The core ML model is a **weighted recursive least-squares (RLS) regressor** that incrementally learns the target word's direction in 300-dimensional embedding space. It lives in `online_learner.py` as `OnlineTargetLearner`.

**What it learns:** Each guess word has a known embedding vector. The game's feedback (score, rank, status) tells us roughly how aligned that vector is with the unknown target direction. The learner fits a direction vector `w` such that `w · x ≈ y` for each observation vector `x` with target value `y`.

**How it updates:** Each new observation triggers a single-step Sherman-Morrison update — equivalent to solving ridge regression but O(d²) per step instead of O(d³):

```text
A_inv ← A_inv - (A_inv · x · x^T · A_inv) / (1 + x^T · A_inv · x)
b     ← b + x · y
```

The estimated target direction is `normalize(A_inv · b)`.

**Adaptive regularization:** The ridge parameter `λ` controls how much the learner trusts its prior (uniform/no-information) versus the data. With few guesses, you want strong regularization to avoid overfitting to noise. With many guesses, you want the data to dominate:

```text
λ = max(0.3, 6.0 / (1 + 0.5 × n_guesses))
```

This gives `λ ≈ 6.0` at game start, `λ ≈ 2.0` after 8 guesses, and `λ ≈ 0.5` after 30+ guesses.

### 3. Multi-Signal Learning

The learner receives four types of training signals from each set of guesses:

**Absolute targets** — Each guess produces a calibrated target in [-1, 1] from its score, rank, and status (see "Observation Targets" below). This is the primary signal: "this guess has similarity ~0.6 to the target direction."

**Pairwise preference constraints** — For every pair of guesses with sufficiently different targets, the learner gets a constraint: "the hotter guess should align more with the target than the colder guess." The training input is the difference vector `(hot_vec - cold_vec)` with a positive target. Pairs where both guesses have explicit numeric ranks get a 1.5x reliability bonus (vs 1.0x for status-only pairs).

**Negative repulsion** — Guesses with very low or negative scores are strong directional signals: "the target is NOT in this direction." The learner fits on the negated vector `-x` with a positive target, explicitly pushing the estimate away.

**Positive-vs-negative margin** — When both promising and negative guesses exist, margin updates reinforce the separation: the difference vector between a positive and negative guess should have high similarity to the target. This is especially useful when the learner has a mix of "warm" and "cold/far" observations.

### 4. Observation Target Construction

Each guess is converted into a calibrated training target in [-1, 1] with associated reliability weights:

- **Ranked guesses** (Semantle shows a numeric rank): The target is a weighted blend of a rank-based target (`rank_to_unit_target`) and a score-based target (`score_to_unit_target`). Higher ranks produce targets closer to +1. The weight increases with rank (hotter = more informative) and with rank/score agreement (if both signals agree, the observation is more trustworthy).

- **Status-based guesses** (no numeric rank, just "far"/"cold"/"tepid"): The target blends a coarse status target with the score-based target. These get lower base weights since status is less precise. However, strongly negative scores boost the weight because they provide clear directional information ("definitely not this way").

- **Negativity strength**: Derived from how far below zero the score is relative to the game's anchor scores. A score of -20 in a game where rank-1 is at 10.0 produces high negativity (~0.7), which increases both the absolute and pairwise weights.

### 5. Weighted Centroid Ensemble

The RLS learner can be sensitive to early outliers (one bad observation with high weight can skew the direction). As a stabilizer, the system also computes a **weighted centroid** — a simple weighted average of observation vectors, excluding strongly negative guesses (target < -0.30):

```text
centroid = Σ (weight_i × vec_i) / ‖Σ (weight_i × vec_i)‖
```

The final ML direction is a 75/25 blend of the RLS direction and the centroid direction. The centroid provides a complementary "average direction of promising guesses" signal that is naturally robust to individual outliers.

### 6. Bayesian Exploration Bonus

With few guesses, the target estimate is highly uncertain. A pure exploitation strategy (always suggest the highest-scoring candidate) can get stuck in a local region of embedding space.

The `A_inv` matrix from the RLS learner is the **posterior covariance** — it directly encodes how uncertain the learner is about each direction. The predictive variance for a candidate vector `x` is:

```text
uncertainty(x) = x^T · A_inv · x
```

Directions where many guesses have been made have low uncertainty. Unexplored directions have high uncertainty. The system adds a UCB-style exploration bonus:

```text
explore_weight = 0.25 × (1 - confidence)
final_score = blended_score + explore_weight × normalized_uncertainty
```

Early game (low confidence): uncertain directions get a meaningful boost, encouraging the user to explore different parts of the embedding space. Late game (high confidence): the bonus shrinks to zero and the system is pure exploitation.

### 7. Score Normalization (Z-Score + Sigmoid)

Both the baseline and ML scores need normalization before blending. The system uses **z-score + sigmoid normalization** instead of MinMax:

```text
z = (values - mean) / std
normalized = sigmoid(z) = 1 / (1 + exp(-z))
```

**Why not MinMax?** MinMax maps the best score to 1.0 and worst to 0.0, destroying magnitude information. A clear leader (scores 0.95, 0.50, 0.30) and an uncertain ranking (0.55, 0.50, 0.45) look nearly identical after MinMax. Z-score + sigmoid preserves the relative spread: a clear outlier stays clearly separated.

### 8. Quality Prior (Log-Odds)

Not all words are equally likely Semantle answers. Common base forms ("water", "run") are much more likely than rare inflections ("watered", "running") or proper-noun-like terms. The system computes a quality prior for each candidate based on word frequency and morphological form.

The prior is applied in **log-odds (logit) space** for principled separation:

```text
logit = log(score / (1 - score))
adjusted_logit = logit + strength × (prior - 0.5)
adjusted_score = sigmoid(adjusted_logit)
```

This creates wider separation between high-quality and low-quality candidates than a simple multiplicative approach (which compresses differences near the extremes).

### 9. Suggestion Blending and Output

The final suggestion pipeline:

1. **Baseline scores**: Clue solver ranks candidates by rank-space loss → z-score + sigmoid normalize
2. **ML scores**: RLS learner dot-product with candidates → centroid ensemble blend → z-score + sigmoid normalize
3. **Blend**: `final = (1 - ml_weight) × baseline + ml_weight × ML`, where `ml_weight` scales with learner confidence (more data = more ML influence)
4. **Exploration bonus**: Add uncertainty-weighted bonus (decays with confidence)
5. **Quality prior**: Adjust in log-odds space
6. **Lemma dedup**: Prevent the same word family from consuming multiple top slots (e.g., "run"/"running"/"runs")
7. **Invalid exclusion**: Remove user-marked invalid words
8. **Output**: Top-N candidates by adjusted score

## CLI Options

- `--word`: neighbor query mode
- `--clue WORD:RANK`: clue mode input (`1-999`, higher is closer)
- `--play`: interactive play mode
- `--suggestions`: default suggestion count in play mode (default `5`)
- `--no-online-ml`: disable online learner blending and use baseline solver only
- `--top999-score`, `--top990-score`, `--top1-score`: play-mode anchors
- `--topk`: output count in neighbor/clue mode (default `10`)
- `--gensim-model`: model name (default `word2vec-google-news-300`)
- `--candidate-size`: clue/play candidate pool size (default `50000`)

## Caching and Performance

Clue/play mode caches candidate vectors in:

- `semantle_candidates_<model>_<candidate_size>.npz`
- `.semantle_cache/candidate_meta_<model>_<candidate_size>.npz`
- `.semantle_cache/invalid_words.txt`

This makes repeated runs much faster.

For a full technical design and rollout plan, see:

- `docs/IMPLEMENTATION_PLAN.md`

## Limitations

- This is an approximation, not Semantle’s exact internal corpus/model.
- OOV words may fail depending on the selected model.
- Proper nouns and inflections can behave differently than expected.
