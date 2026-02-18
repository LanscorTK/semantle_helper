# Semantle Helper Technical Implementation Plan

This document is the engineering-level plan for improving suggestion quality in play mode.
It complements `README.md`, which remains a brief usage guide.

## Scope

Goals:

1. Reduce suggestions that are syntactically valid but poor Semantle guesses.
2. Reduce inflected variants when base forms are better (`shortens` vs `shorten`).
3. Avoid repeatedly suggesting words that users already confirmed as invalid in Semantle.
4. Keep current solving strength while improving practical guess quality.

Non-goals:

1. Reproducing Semantle's exact hidden corpus/model.
2. Perfect lemmatization across all English edge cases.
3. Introducing heavy external services or online APIs.

## Current Implementation Status

Implemented in current codebase:

1. Persistent invalid-word memory in `.semantle_cache/invalid_words.txt`.
2. Play-mode commands: `invalid`, `valid`, `invalids`, `clear-invalids yes`.
3. Candidate metadata cache in `.semantle_cache/candidate_meta_<model>_<size>.npz`.
4. Quality-prior reranking using frequency + inflection + proper-like signals.
5. Lemma-family dedupe in final `suggest` output.

Still iterative/tunable:

1. Penalty coefficients and threshold tuning from real gameplay logs.
2. Optional debug scoring output for quick calibration.

## Current Baseline

Current behavior in `semantle_helper.py`:

1. Candidate vocabulary is mostly frequency-based from `wordfreq` and then filtered by model coverage.
2. Suggestions come from clue solver + online learner blending.
3. No persistent memory of game-rejected words.
4. No explicit morphology-aware deduplication in final top-N output.

Observed issues:

1. Some suggestions are acceptable English tokens but not useful Semantle guesses.
2. Inflected variants can occupy top slots when lemma/base would be more useful.
3. Proper-noun-like or niche words can leak into top suggestions.

## High-Level Design

Add a "candidate quality layer" on top of existing clue + ML scoring:

1. Candidate metadata cache:
   - lemma/base estimate
   - token type hints (base/inflection/proper-noun-like)
   - frequency prior
2. Persistent user feedback memory:
   - invalid-word blacklist (user-marked)
3. Final rerank policy:
   - apply quality prior penalty/boost
   - dedupe by lemma family for final display

The underlying clue solver and online learner remain primary ranking engines.
Quality logic is post-scoring refinement, not a full replacement.

## Data Files

All new files are repo-local under `.semantle_cache/`.

1. `.semantle_cache/invalid_words.txt`
   - One normalized word per line (lowercase).
   - User-managed through CLI commands.

2. `.semantle_cache/candidate_meta_<model>_<size>.npz`
   - Aligned with candidate vocab order.
   - Stores metadata arrays:
     - `word`
     - `lemma`
     - `is_inflected`
     - `is_proper_like`
     - `zipf_freq`
     - `quality_prior`
   - Regenerated when candidate cache changes.

## CLI Additions (Play Mode)

New commands:

1. `invalid <word>`
   - Add word to persistent blacklist.
   - Immediate effect on next `suggest`.

2. `valid <word>`
   - Remove word from blacklist.

3. `invalids`
   - Print current blacklist (sorted).

4. `clear-invalids` (optional safety-confirmed command)
   - Clear blacklist.
   - Recommended to require `clear-invalids yes`.

Command behavior rules:

1. Normalize by current `normalize_query`.
2. Reject invalid token formats using `is_clean_word`.
3. Persist atomically (write temp file then rename).
4. Handle missing file gracefully as empty set.

## Candidate Metadata Strategy

### Lemma/Base Estimation

Use a lightweight rule-based stem/lemma heuristic:

1. Candidate suffix rules for common forms:
   - `-s`, `-es`, `-ies` (plural/3rd singular)
   - `-ed`, `-ing` (past/progressive)
2. Keep candidate base only if:
   - base passes `is_clean_word`
   - base exists in candidate vocab set
3. If no confident base, lemma defaults to word itself.

Rationale:

1. No heavy NLP dependency required.
2. Deterministic and fast for 50k candidates.
3. Good enough for ranking priors and dedupe.

### Proper-Noun-Like Detection

Use simple hints:

1. Low frequency with unusual character pattern relative to common words.
2. If model has casing variants and uppercase/title variant dominates, apply penalty.
3. Maintain this as soft penalty, not hard ban.

### Frequency Prior

Use `wordfreq.zipf_frequency(word, "en")` if available.
Convert to `[0, 1]` prior through clipped scaling:

1. Strong penalty for very low frequency.
2. Mild reward for mid/high frequency common words.
3. Cap reward so model score remains dominant.

## Reranking Pipeline

Given existing blended score from clue + online ML:

1. Filter out any word in `invalid_words`.
2. Multiply by `quality_prior` derived from metadata.
3. Apply lemma-family dedupe when selecting top-N:
   - Prefer highest adjusted score per lemma.
   - Allow multiple variants only if not enough unique lemmas.
4. Keep fallback pool size larger than displayed top-N to avoid over-pruning.

Suggested formula:

`adjusted_score = blended_score * (0.70 + 0.30 * quality_prior)`

Where `quality_prior` combines:

1. frequency prior
2. inflection penalty if base exists and word is inflected
3. proper-like penalty

Recommended initial penalties:

1. inflected-form factor: `0.82`
2. proper-like factor: `0.70`
3. blacklist factor: hard exclusion

## Integration Plan

### Phase 1: User Invalid Memory

Tasks:

1. Add helper functions:
   - `invalid_words_file()`
   - `load_invalid_words()`
   - `save_invalid_words()`
2. Add play commands: `invalid`, `valid`, `invalids`.
3. Exclude invalid words in `print_play_suggestions`.

Acceptance:

1. Invalid word never appears in suggestions after marking.
2. Persisted across script restarts.

### Phase 2: Metadata Cache

Tasks:

1. Add metadata generation aligned with candidate matrix.
2. Save/load metadata cache by model+candidate size.
3. Add checksum/version field for invalidation.

Acceptance:

1. Metadata cache loads instantly on subsequent runs.
2. Cache regenerates safely on mismatch/version bump.

### Phase 3: Quality Prior + Dedupe

Tasks:

1. Compute per-word quality prior.
2. Apply adjusted scoring in final suggestion ordering.
3. Implement lemma-family dedupe selection.

Acceptance:

1. Fewer inflected duplicates in top suggestions.
2. No regression in basic clue/ML ranking behavior.

### Phase 4: Tuning and Safeguards

Tasks:

1. Add constants for penalties and fallback limits.
2. Add optional debug output mode:
   - show base score, prior, penalties, final score.
3. Tune thresholds from real play sessions.

Acceptance:

1. Rejection rate decreases.
2. Suggestion diversity remains acceptable.

## Testing Strategy

Unit-level checks:

1. Lemma heuristics for common cases (`shortens -> shorten`, `disrupts -> disrupt`).
2. Blacklist persistence load/save.
3. Rerank excludes blacklisted words.
4. Dedupe keeps best lemma representative.

Behavior checks:

1. Manual play session where rejected words are marked invalid and never reappear.
2. Mixed clue quality sessions to verify no crash with sparse records.
3. Verify all commands still work (`help`, `amend`, `remove`, `suggest n`).

Performance checks:

1. Metadata build time on first run.
2. Suggest latency after caches exist.

## Rollout Notes

1. Ship in phases to reduce risk.
2. Keep default behavior conservative; penalties should be soft at first.
3. If over-filtering is observed, reduce penalties instead of disabling features.

## Future Enhancements

1. Optional interactive prompt on `suggest` to mark invalid quickly:
   - `mark-invalid <index>`
2. Separate "low-value but valid" list vs "game-invalid" blacklist.
3. Optional external dictionary cross-check as an additional soft prior.
4. Optional background model daemon for faster startup across separate runs.
