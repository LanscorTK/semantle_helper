#!/usr/bin/env python3
"""Semantle helper using a single embedding-based approach.

Features:
- Neighbor mode: suggest words semantically close to a query.
- Clue mode: combine Semantle clues (WORD:RANK) to suggest likely targets.
- Play mode: record guesses while playing and suggest next guesses.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

try:
    import gensim.downloader as gensim_api
except ImportError:  # pragma: no cover - handled at runtime
    gensim_api = None

try:
    from wordfreq import top_n_list, zipf_frequency
except ImportError:  # pragma: no cover - handled at runtime
    top_n_list = None
    zipf_frequency = None

from online_learner import OnlineObservation, OnlineTargetLearner


# -------------------- Defaults --------------------
DEFAULT_GENSIM_MODEL = "word2vec-google-news-300"
DEFAULT_CANDIDATE_SIZE = 50_000
DEFAULT_TOPK = 10
DEFAULT_PLAY_SUGGESTIONS = 5
STATUS_LABELS = {"cold", "tepid", "far"}
SEMANTLE_WEAKEST_RANK = 1
SEMANTLE_HOTTEST_RANK = 999
# Online ridge regression learner hyperparameters.
ONLINE_LEARNER_RIDGE = 2.0                # L2 regularization for RLS updates
ONLINE_RERANK_POOL = 250                  # Candidate pool size for ML reranking
ONLINE_ML_MIN_WEIGHT = 0.15              # Min blend weight for ML vs baseline
ONLINE_ML_MAX_WEIGHT = 0.70              # Max blend weight for ML vs baseline
ONLINE_PAIR_GAP_MIN = 0.08              # Min target gap to form a pairwise constraint
ONLINE_MAX_PAIR_UPDATES = 1200           # Cap on pairwise update count (O(n^2) mitigation)
ONLINE_PAIR_BASE_WEIGHT = 0.85          # Base reliability for pairwise learning
ONLINE_NEGATIVE_REPEL_BASE = 0.90       # Base weight for "move away" updates
ONLINE_NEGATIVE_REPEL_MIN = 0.22        # Min negativity to trigger repulsion
ONLINE_NEGATIVE_MARGIN_WEIGHT = 0.80    # Weight for positive-vs-negative margin updates
ONLINE_MAX_NEG_MARGIN_UPDATES = 800     # Cap on margin update count
# Margin threshold: observations above this target are treated as "positive" for
# margin learning. Set to -0.10 (not 0.22) so cold/far guesses can still form
# preferences ("cold is less bad than far").
ONLINE_MARGIN_POS_THRESHOLD = -0.10
# Observation target blending weights. Rank is more reliable than score because
# Semantle's score scale varies daily while rank is always 1-999.
ONLINE_RANKED_RANK_WEIGHT = 0.78        # Weight for rank-derived target (ranked guesses)
ONLINE_RANKED_SCORE_WEIGHT = 0.22       # Weight for score-derived target (ranked guesses)
ONLINE_STATUS_STATUS_WEIGHT = 0.58      # Weight for status-derived target (unranked guesses)
ONLINE_STATUS_SCORE_WEIGHT = 0.42       # Weight for score-derived target (unranked guesses)
QUALITY_PRIOR_BLEND_BASE = 0.70       # (legacy, kept for reference)
QUALITY_PRIOR_BLEND_SPAN = 0.30       # (legacy, kept for reference)
QUALITY_PRIOR_LOGIT_STRENGTH = 1.2    # Log-odds shift per unit prior deviation from 0.5
QUALITY_INFLECTED_FACTOR = 0.82
QUALITY_PROPER_LIKE_FACTOR = 0.70
QUALITY_CACHE_SCHEMA = 1
PLAY_SUGGESTION_POOL_BUFFER = 80
CACHE_DIR_NAME = ".semantle_cache"
INVALID_WORDS_FILE_NAME = "invalid_words.txt"


# -------------------- Data structures --------------------
@dataclass
class ClueData:
    word: str
    observed_rank_external: int
    observed_rank_internal: int
    sims: np.ndarray
    sorted_sims: np.ndarray
    target_sim: float
    weight: float


@dataclass
class ScoreAnchors:
    top2: float
    top10: float
    top1000: float


@dataclass
class GuessRecord:
    score: float
    provided_rank_external: int
    score_rank_external: int
    status: str | None = None


@dataclass
class CandidateQualityData:
    lemmas: np.ndarray
    is_inflected: np.ndarray
    is_proper_like: np.ndarray
    zipf_freq: np.ndarray
    quality_prior: np.ndarray


def display_rank_fields(record: GuessRecord) -> Tuple[str, str]:
    """Return display values for RANK/SCORE_RANK.

    Status-based entries represent guesses outside visible top-1000 ranking,
    so rank columns are shown as empty.
    """
    if record.status is not None:
        return "", ""
    return str(record.provided_rank_external), str(record.score_rank_external)


# -------------------- Basic helpers --------------------
def normalize_query(word: str) -> str:
    return word.strip().lower()


def is_clean_word(word: str) -> bool:
    """Keep simple alphabetic tokens that match typical Semantle guesses."""
    return word.isalpha() and 2 <= len(word) <= 24


def safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text).strip("_")


def cache_file_for_candidates(model_name: str, candidate_size: int) -> Path:
    return Path(f"semantle_candidates_{safe_name(model_name)}_{candidate_size}.npz")


def project_cache_dir() -> Path:
    return Path(CACHE_DIR_NAME)


def candidate_meta_cache_file(model_name: str, candidate_size: int) -> Path:
    return project_cache_dir() / f"candidate_meta_{safe_name(model_name)}_{candidate_size}.npz"


def invalid_words_file() -> Path:
    return project_cache_dir() / INVALID_WORDS_FILE_NAME


def ensure_project_cache_dir() -> Path:
    cache_dir = project_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def load_invalid_words() -> set[str]:
    path = invalid_words_file()
    if not path.exists():
        return set()

    out: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        token = normalize_query(raw_line)
        if not token or not is_clean_word(token):
            continue
        out.add(token)
    return out


def save_invalid_words(words: set[str]) -> None:
    ensure_project_cache_dir()
    path = invalid_words_file()
    tmp = path.with_suffix(path.suffix + ".tmp")
    cleaned = sorted(token for token in words if is_clean_word(token))
    payload = "\n".join(cleaned)
    if payload:
        payload += "\n"
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)


def print_invalid_words(words: set[str]) -> None:
    print("-" * 60)
    if not words:
        print("Invalid word list is empty.")
        print("-" * 60)
        return

    print(f"Invalid words ({len(words)}):")
    for idx, token in enumerate(sorted(words), start=1):
        print(f"{idx:2d}. {token}")
    print("-" * 60)


def vocab_signature(vocab: Sequence[str]) -> str:
    digest = hashlib.sha1()
    for word in vocab:
        digest.update(word.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def guess_base_forms(word: str) -> List[str]:
    """Return ordered base-form candidates for a token."""
    out: List[str] = []

    if word.endswith("ies") and len(word) > 4:
        out.append(word[:-3] + "y")
    if word.endswith("es") and len(word) > 4:
        out.append(word[:-2])
        out.append(word[:-1])
    if word.endswith("s") and len(word) > 3 and not word.endswith("ss"):
        out.append(word[:-1])

    if word.endswith("ing") and len(word) > 5:
        stem = word[:-3]
        out.append(stem)
        out.append(stem + "e")
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            out.append(stem[:-1])

    if word.endswith("ed") and len(word) > 4:
        stem = word[:-2]
        out.append(stem)
        out.append(stem + "e")
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            out.append(stem[:-1])

    uniq: List[str] = []
    seen = {word}
    for cand in out:
        if cand in seen:
            continue
        seen.add(cand)
        uniq.append(cand)
    return uniq


def infer_candidate_lemma(word: str, vocab_set: set[str], model) -> str:
    for cand in guess_base_forms(word):
        if not is_clean_word(cand):
            continue
        if cand in vocab_set or resolve_gensim_token(cand, model) is not None:
            return cand
    return word


def get_zipf_frequency(word: str) -> float:
    if zipf_frequency is None:
        return 3.5
    try:
        return float(zipf_frequency(word, "en"))
    except (ValueError, TypeError):
        return 3.5


def infer_proper_like(word: str, model, zipf: float) -> bool:
    if word not in model.key_to_index and word.capitalize() in model.key_to_index:
        return True
    if zipf < 2.2 and len(word) >= 6:
        return True
    return False


def compute_quality_prior(
    is_inflected: bool,
    is_proper_like: bool,
    zipf: float,
) -> float:
    freq_scaled = float(np.clip((zipf - 2.6) / 3.0, 0.0, 1.0))
    prior = 0.72 + 0.28 * freq_scaled
    if is_inflected:
        prior *= QUALITY_INFLECTED_FACTOR
    if is_proper_like:
        prior *= QUALITY_PROPER_LIKE_FACTOR
    return float(np.clip(prior, 0.20, 1.0))


def build_candidate_quality_data(
    candidate_vocab: Sequence[str],
    model,
) -> CandidateQualityData:
    vocab_set = set(candidate_vocab)
    lemmas: List[str] = []
    is_inflected: List[bool] = []
    is_proper_like: List[bool] = []
    zipf_values: List[float] = []
    priors: List[float] = []

    for word in candidate_vocab:
        lemma = infer_candidate_lemma(word, vocab_set, model)
        inflected = lemma != word
        zipf = get_zipf_frequency(word)
        proper_like = infer_proper_like(word, model, zipf)
        quality_prior = compute_quality_prior(
            is_inflected=inflected,
            is_proper_like=proper_like,
            zipf=zipf,
        )

        lemmas.append(lemma)
        is_inflected.append(inflected)
        is_proper_like.append(proper_like)
        zipf_values.append(zipf)
        priors.append(quality_prior)

    return CandidateQualityData(
        lemmas=np.array(lemmas, dtype=object),
        is_inflected=np.asarray(is_inflected, dtype=bool),
        is_proper_like=np.asarray(is_proper_like, dtype=bool),
        zipf_freq=np.asarray(zipf_values, dtype=np.float32),
        quality_prior=np.asarray(priors, dtype=np.float32),
    )


def load_or_create_candidate_quality_data(
    model,
    model_name: str,
    candidate_size: int,
    candidate_vocab: Sequence[str],
) -> CandidateQualityData:
    ensure_project_cache_dir()
    cache_file = candidate_meta_cache_file(model_name, candidate_size)
    signature = vocab_signature(candidate_vocab)

    if cache_file.exists():
        try:
            data = np.load(cache_file, allow_pickle=True, mmap_mode="r")
            cached_model = data["model_name"].item()
            cached_size = int(data["candidate_size"].item())
            cached_signature = data["vocab_signature"].item()
            cached_schema = int(data["schema_version"].item())
            if (
                cached_model == model_name
                and cached_size == candidate_size
                and cached_signature == signature
                and cached_schema == QUALITY_CACHE_SCHEMA
            ):
                return CandidateQualityData(
                    lemmas=np.asarray(data["lemmas"], dtype=object),
                    is_inflected=np.asarray(data["is_inflected"], dtype=bool),
                    is_proper_like=np.asarray(data["is_proper_like"], dtype=bool),
                    zipf_freq=np.asarray(data["zipf_freq"], dtype=np.float32),
                    quality_prior=np.asarray(data["quality_prior"], dtype=np.float32),
                )
        except (OSError, KeyError, ValueError) as exc:
            import warnings
            warnings.warn(f"Rebuilding quality cache: {exc}")

    built = build_candidate_quality_data(candidate_vocab, model)
    np.savez_compressed(
        cache_file,
        schema_version=QUALITY_CACHE_SCHEMA,
        model_name=model_name,
        candidate_size=candidate_size,
        vocab_signature=signature,
        lemmas=built.lemmas,
        is_inflected=built.is_inflected,
        is_proper_like=built.is_proper_like,
        zipf_freq=built.zipf_freq,
        quality_prior=built.quality_prior,
    )
    return built


def semantle_rank_to_internal(external_rank: int, max_internal_rank: int) -> int:
    """Map Semantle proximity rank to internal candidate-rank space.

    Semantle convention used here:
    - rank 999: hottest non-answer word
    - rank 1: weakest word still inside Semantle's top-1000 list

    Internal convention:
    - rank 1: hottest candidate
    """
    if max_internal_rank <= 1:
        return 1

    clamped = int(np.clip(external_rank, SEMANTLE_WEAKEST_RANK, SEMANTLE_HOTTEST_RANK))
    ratio = (clamped - SEMANTLE_WEAKEST_RANK) / (SEMANTLE_HOTTEST_RANK - SEMANTLE_WEAKEST_RANK)

    # Log-scale projection: Semantle top-1000 rank range maps onto the full candidate pool.
    log_internal = np.log(float(max_internal_rank)) * (1.0 - ratio)
    internal = int(np.rint(np.exp(log_internal)))
    return int(np.clip(internal, 1, max_internal_rank))


# -------------------- Model and vocabulary loading --------------------
def load_gensim_model(model_name: str):
    """Load pretrained keyed vectors from gensim-data (download once)."""
    if gensim_api is None:
        raise RuntimeError("Missing dependency 'gensim'. Install with: pip install gensim")

    print(f"Loading gensim model '{model_name}'...")
    return gensim_api.load(model_name)


def resolve_gensim_token(query: str, model) -> str | None:
    """Try common casing variants before treating a word as out-of-vocabulary."""
    for candidate in (query, query.lower(), query.capitalize(), query.upper()):
        if candidate in model.key_to_index:
            return candidate
    return None


def unit_vector(model, token: str) -> np.ndarray:
    """Fetch and L2-normalize a token vector."""
    vec = np.asarray(model.get_vector(token), dtype=np.float32)
    return vec / (np.linalg.norm(vec) + 1e-9)


def build_vocab_from_wordfreq(size: int, multiplier: int = 3) -> List[str]:
    """Build a frequent-word candidate vocabulary for clue solving."""
    if top_n_list is None:
        raise RuntimeError("Missing dependency 'wordfreq'. Install with: pip install wordfreq")

    raw_words = top_n_list("en", size * multiplier)
    vocab: List[str] = []
    seen = set()

    for word in raw_words:
        token = normalize_query(word)
        if not is_clean_word(token):
            continue
        if token in seen:
            continue

        seen.add(token)
        vocab.append(token)

        if len(vocab) >= size:
            break

    return vocab


# -------------------- Neighbor mode --------------------
def top_k_similar(query_word: str, k: int, model) -> List[Tuple[str, float]]:
    """Top-k nearest neighbors from word2vec vectors."""
    query = normalize_query(query_word)
    token = resolve_gensim_token(query, model)

    if token is None:
        raise ValueError(
            f"'{query_word}' is not in model vocabulary. Try another word or model."
        )

    # Pull extra neighbors so we can filter punctuation/multi-token artifacts.
    raw = model.most_similar(token, topn=max(60, k * 8))
    out: List[Tuple[str, float]] = []
    seen = {query}

    for candidate, score in raw:
        cleaned = normalize_query(candidate)
        if cleaned in seen or not is_clean_word(cleaned):
            continue

        seen.add(cleaned)
        out.append((cleaned, float(score)))
        if len(out) == k:
            break

    return out


# -------------------- Candidate matrix cache --------------------
def load_or_create_candidate_matrix(
    model,
    model_name: str,
    candidate_size: int,
) -> Tuple[List[str], np.ndarray]:
    """Build/load candidate vectors used in clue and play mode.

    Candidate words come from frequent English words (wordfreq) filtered to terms
    that exist in the model vocabulary.
    """
    cache_file = cache_file_for_candidates(model_name, candidate_size)

    if cache_file.exists():
        data = np.load(cache_file, allow_pickle=True, mmap_mode="r")
        cached_model = data["model_name"].item()
        cached_size = int(data["candidate_size"].item())
        if cached_model == model_name and cached_size == candidate_size:
            vocab = data["vocab"].tolist()
            vectors = np.asarray(data["vectors_norm"], dtype=np.float32)
            return vocab, vectors

    seed_vocab = build_vocab_from_wordfreq(candidate_size)

    vocab: List[str] = []
    vectors: List[np.ndarray] = []

    for token in seed_vocab:
        model_token = resolve_gensim_token(token, model)
        if model_token is None:
            continue

        vocab.append(token)
        vectors.append(unit_vector(model, model_token))

        if len(vocab) >= candidate_size:
            break

    if not vocab:
        raise RuntimeError("No overlap between candidate words and model vocabulary.")

    vectors_norm = np.vstack(vectors).astype(np.float32)

    np.savez_compressed(
        cache_file,
        model_name=model_name,
        candidate_size=candidate_size,
        vocab=np.array(vocab, dtype=object),
        vectors_norm=vectors_norm,
    )

    return vocab, vectors_norm


# -------------------- Clue mode parsing --------------------
def parse_clues(clue_args: Sequence[str]) -> List[Tuple[str, int]]:
    """Parse repeated WORD:RANK clues from CLI.

    Rank is Semantle proximity rank in [1, 999], where higher means closer.
    """
    clues: List[Tuple[str, int]] = []
    seen = set()

    for raw in clue_args:
        if ":" not in raw:
            raise ValueError(f"Invalid clue '{raw}'. Use WORD:RANK")

        word_raw, rank_raw = raw.split(":", 1)
        word = normalize_query(word_raw)

        if not is_clean_word(word):
            raise ValueError(f"Invalid clue word '{word_raw}'")

        try:
            rank = int(rank_raw)
        except ValueError as exc:
            raise ValueError(f"Invalid rank in clue '{raw}'") from exc

        if not (SEMANTLE_WEAKEST_RANK <= rank <= SEMANTLE_HOTTEST_RANK):
            raise ValueError(
                f"Rank must be between {SEMANTLE_WEAKEST_RANK} and {SEMANTLE_HOTTEST_RANK} in clue '{raw}'"
            )

        # Duplicate clue words add no information; ignore them.
        if word in seen:
            continue

        seen.add(word)
        clues.append((word, rank))

    if not clues:
        raise ValueError("No valid clues provided")

    return clues


# -------------------- Play mode score mapping --------------------
def validate_score_anchors(anchors: ScoreAnchors) -> None:
    """Require strict score ordering and reasonable ranges."""
    if not (anchors.top2 > anchors.top10 > anchors.top1000):
        raise ValueError(
            "Score anchors must satisfy: rank999_score > rank990_score > rank1_score"
        )
    if anchors.top2 > 99.0:
        raise ValueError(
            "rank999 score seems too high (>99); did you enter the answer score (100)?"
        )
    if (anchors.top2 - anchors.top1000) < 5.0:
        raise ValueError(
            "Score range too narrow (<5 between rank999 and rank1); check your anchor values"
        )


def prompt_float(prompt_text: str) -> float:
    while True:
        raw = input(prompt_text).strip()
        try:
            return float(raw)
        except ValueError:
            print("Please enter a valid number.")


def get_score_anchors_from_args_or_prompt(args: argparse.Namespace) -> ScoreAnchors:
    provided = [args.top2_score, args.top10_score, args.top1000_score]

    if any(value is not None for value in provided):
        if not all(value is not None for value in provided):
            raise ValueError(
                "If using score flags, provide all: --top999-score, --top990-score, --top1-score"
            )
        anchors = ScoreAnchors(
            top2=float(args.top2_score),
            top10=float(args.top10_score),
            top1000=float(args.top1000_score),
        )
        validate_score_anchors(anchors)
        return anchors

    print("Enter today's Semantle reference similarity scores:")
    anchors = ScoreAnchors(
        top2=prompt_float("- nearest non-answer word score (rank 999): "),
        top10=prompt_float("- 10th nearest word score (rank 990): "),
        top1000=prompt_float("- weakest ranked word score (rank 1): "),
    )
    validate_score_anchors(anchors)
    return anchors


def estimate_rank_from_score(score: float, anchors: ScoreAnchors, max_external_rank: int) -> int:
    """Map similarity score to Semantle proximity rank.

    External ranking convention used here:
    - rank 999: hottest non-answer word
    - rank 990: 10th-hottest non-answer word
    - rank 1: weakest word still inside Semantle's top-1000 list
    """
    # Log-space interpolation: rank positions 1, 10, 999 map to log(1)=0, log(10), log(999).
    log1 = 0.0
    log10 = float(np.log(10.0))
    log999 = float(np.log(999.0))

    s999 = anchors.top2
    s990 = anchors.top10
    s1 = anchors.top1000

    max_rank = min(max_external_rank, SEMANTLE_HOTTEST_RANK)

    # score==100 (exact answer) is handled by caller before this function.
    if score >= s999:
        return max_rank

    if score >= s990:
        t = (score - s999) / (s990 - s999)
        log_pos = log1 + t * (log10 - log1)
    elif score >= s1:
        t = (score - s990) / (s1 - s990)
        log_pos = log10 + t * (log999 - log10)
    else:
        slope = (log999 - log10) / (s1 - s990)
        log_pos = log999 + (score - s1) * slope

    position = int(np.rint(np.exp(log_pos)))
    rank = (SEMANTLE_HOTTEST_RANK + 1) - position
    return int(np.clip(rank, SEMANTLE_WEAKEST_RANK, max_rank))


def rank_to_unit_target(rank_external: int) -> float:
    """Convert Semantle external rank (1..999, hotter is larger) to [-1, 1]."""
    denom = float(SEMANTLE_HOTTEST_RANK - SEMANTLE_WEAKEST_RANK)
    ratio = (float(rank_external) - float(SEMANTLE_WEAKEST_RANK)) / max(denom, 1e-9)
    return float(np.clip((2.0 * ratio) - 1.0, -1.0, 1.0))


def score_to_unit_target(score: float, anchors: ScoreAnchors, max_external_rank: int) -> float:
    """Convert score into a rank-derived target in [-1, 1]."""
    rank = estimate_rank_from_score(score=score, anchors=anchors, max_external_rank=max_external_rank)
    return rank_to_unit_target(rank)


def status_to_unit_target(status: str) -> float:
    """Map coarse Semantle status labels onto weak regression targets."""
    status = normalize_query(status)
    if status == "far":
        return -0.65
    if status == "cold":
        return -0.15
    return 0.35  # tepid


def negativity_strength_from_score(score: float, anchors: ScoreAnchors) -> float:
    """Quantify how strongly a score indicates "move away from this direction"."""
    s1 = float(anchors.top1000)
    below_ranked_floor = max(0.0, s1 - float(score))
    negative_bonus = max(0.0, -float(score))
    scaled = (below_ranked_floor / 6.0) + (negative_bonus / 11.0)
    return float(np.clip(1.0 - np.exp(-scaled), 0.0, 1.0))


def build_online_observation_target(
    record: GuessRecord,
    anchors: ScoreAnchors,
    max_external_rank: int,
) -> Tuple[float, float, float, float]:
    """Build one calibrated target per guess plus reliability weights.

    Returns:
        (target_value, absolute_weight, pairwise_weight, negativity_strength)
    """
    score_target = score_to_unit_target(record.score, anchors, max_external_rank)
    denom = float(SEMANTLE_HOTTEST_RANK - SEMANTLE_WEAKEST_RANK)
    heat = (float(record.provided_rank_external) - float(SEMANTLE_WEAKEST_RANK)) / max(denom, 1e-9)
    heat = float(np.clip(heat, 0.0, 1.0))
    neg_strength = negativity_strength_from_score(record.score, anchors)

    if record.status is None:
        rank_target = rank_to_unit_target(record.provided_rank_external)
        disagreement = abs(record.provided_rank_external - record.score_rank_external) / max(denom, 1e-9)
        agreement = 1.0 - float(np.clip(disagreement, 0.0, 1.0))

        target = ONLINE_RANKED_RANK_WEIGHT * rank_target + ONLINE_RANKED_SCORE_WEIGHT * score_target
        # Absolute weight: base 0.55, boosted by hotness (informative guesses) and negativity
        # (strong directional signals). Scaled by rank/score agreement (more trustworthy when
        # the rank and score-inferred rank agree).
        abs_weight = (0.55 + 0.50 * heat + 0.55 * neg_strength) * (0.65 + 0.35 * agreement)
        pair_weight = (0.65 + 0.55 * heat + 0.80 * neg_strength) * (0.65 + 0.35 * agreement)
        return (
            float(np.clip(target, -1.0, 1.0)),
            float(abs_weight),
            float(pair_weight),
            float(neg_strength),
        )

    # Status-based guesses (no explicit rank). Lower base weights because status is coarser.
    # Negativity boosts weight (strong directional signal) but does NOT shift the target —
    # the target already reflects negativity via status_to_unit_target and score_to_unit_target.
    status_target = status_to_unit_target(record.status)
    target = ONLINE_STATUS_STATUS_WEIGHT * status_target + ONLINE_STATUS_SCORE_WEIGHT * score_target
    abs_weight = 0.35 + 0.30 * heat + 0.95 * neg_strength
    pair_weight = 0.30 + 0.25 * heat + 1.05 * neg_strength
    return (
        float(np.clip(target, -1.0, 1.0)),
        float(abs_weight),
        float(pair_weight),
        float(neg_strength),
    )


def minmax_normalize(values: np.ndarray) -> np.ndarray:
    """Normalize a 1D array into [0, 1] with flat-array protection."""
    if values.size == 0:
        return values.astype(np.float32)

    lo = float(np.min(values))
    hi = float(np.max(values))
    if hi - lo <= 1e-9:
        return np.full(values.shape, 0.5, dtype=np.float32)

    return ((values - lo) / (hi - lo)).astype(np.float32)


def zscore_sigmoid_normalize(values: np.ndarray) -> np.ndarray:
    """Z-score normalize then squash through sigmoid to (0, 1).

    Unlike minmax, this preserves relative magnitude: a clear leader
    (0.95, 0.50, 0.30) keeps a wider gap than an uncertain ranking
    (0.55, 0.50, 0.45).
    """
    if values.size == 0:
        return values.astype(np.float32)

    mean = float(np.mean(values))
    std = max(float(np.std(values)), 1e-9)
    z = (values - mean) / std
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def build_online_target_vector(
    records: Dict[str, GuessRecord],
    model,
    anchors: ScoreAnchors,
    max_external_rank: int,
) -> Tuple[np.ndarray | None, float, OnlineTargetLearner]:
    """Fit an online target estimator from current play-mode records.

    Returns (target_vector, confidence, learner). The learner is returned so
    callers can extract posterior uncertainty via candidate_uncertainties().

    Learning uses two signal types:
    - Absolute clue targets per guess (score/rank/status fused once per guess).
    - Pairwise preference constraints (hotter guesses should align more with target).
    """
    # Adaptive regularization: strong prior early (few observations), loose late (many).
    # Schedule: lambda ≈ 6.0 (0 obs) → 2.0 (8 obs) → 0.5 (30+ obs).
    n_records = len(records)
    ridge = max(0.3, 6.0 / (1.0 + 0.5 * n_records))
    learner = OnlineTargetLearner(dim=int(model.vector_size), ridge_lambda=ridge)
    observations: List[OnlineObservation] = []

    for word, rec in records.items():
        token = resolve_gensim_token(word, model)
        if token is None:
            continue

        vec = unit_vector(model, token)
        target, abs_weight, pair_weight, neg_strength = build_online_observation_target(
            record=rec,
            anchors=anchors,
            max_external_rank=max_external_rank,
        )
        observations.append(
            OnlineObservation(
                vec=vec,
                target=target,
                abs_weight=abs_weight,
                pair_weight=pair_weight,
                has_explicit_rank=rec.status is None,
                negativity=neg_strength,
            )
        )
        learner.partial_fit(vec, target, weight=abs_weight)

    pair_updates = 0
    pair_candidates: List[Tuple[float, float, int, int]] = []
    n_obs = len(observations)

    for i in range(n_obs):
        oi = observations[i]
        for j in range(i + 1, n_obs):
            oj = observations[j]
            gap = oi.target - oj.target
            if abs(gap) < ONLINE_PAIR_GAP_MIN:
                continue

            if gap > 0.0:
                hi_idx, lo_idx = i, j
            else:
                hi_idx, lo_idx = j, i
                gap = -gap

            hi = observations[hi_idx]
            lo = observations[lo_idx]
            reliability = float(np.sqrt(max(hi.pair_weight * lo.pair_weight, 1e-9)))
            if hi.has_explicit_rank and lo.has_explicit_rank:
                explicit_bonus = 1.50
            elif hi.has_explicit_rank or lo.has_explicit_rank:
                explicit_bonus = 1.20
            else:
                explicit_bonus = 1.0
            pair_weight = ONLINE_PAIR_BASE_WEIGHT * reliability * explicit_bonus * float(gap)
            pair_candidates.append((pair_weight, float(gap), hi_idx, lo_idx))

    if len(pair_candidates) > ONLINE_MAX_PAIR_UPDATES:
        pair_candidates.sort(key=lambda item: item[0], reverse=True)
        pair_candidates = pair_candidates[:ONLINE_MAX_PAIR_UPDATES]

    for pair_weight, gap, hi_idx, lo_idx in pair_candidates:
        diff = observations[hi_idx].vec - observations[lo_idx].vec
        delta_target = float(np.clip(0.50 * gap, 0.06, 1.0))
        learner.partial_fit(diff, delta_target, weight=pair_weight)
        pair_updates += 1

    # When no observation has a positive target, repulsion alone causes oscillation.
    # Scale repel weight down and add a weak centroid seed toward the least-negative guess.
    n_positive = sum(1 for obs in observations if obs.target > 0.0)
    repel_scale = 1.0 if n_positive > 0 else 0.50

    repel_updates = 0
    for obs in observations:
        if obs.negativity < ONLINE_NEGATIVE_REPEL_MIN:
            continue
        repel_weight = ONLINE_NEGATIVE_REPEL_BASE * (0.55 + 0.45 * obs.negativity) * obs.pair_weight * repel_scale
        repel_target = float(np.clip(0.35 + 0.55 * obs.negativity, 0.18, 1.0))
        learner.partial_fit(-obs.vec, repel_target, weight=repel_weight)
        repel_updates += 1

    # Centroid seed: when all observations are negative, use the least-negative guesses
    # as a weak positive signal to give the learner a starting direction.
    if n_positive == 0 and observations:
        sorted_obs = sorted(observations, key=lambda o: o.target, reverse=True)
        top_k = sorted_obs[:max(1, len(sorted_obs) // 2)]
        centroid = np.mean([o.vec for o in top_k], axis=0).astype(np.float32)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm > 1e-9:
            centroid /= c_norm
            learner.partial_fit(centroid, 0.20, weight=0.20)

    margin_updates = 0
    # Lower threshold from 0.22 to -0.10 so the learner can form preferences
    # among cold/far guesses ("this cold guess is less bad than that far guess").
    pos_indices = [i for i, obs in enumerate(observations) if obs.target > ONLINE_MARGIN_POS_THRESHOLD]
    neg_indices = [i for i, obs in enumerate(observations) if obs.negativity >= ONLINE_NEGATIVE_REPEL_MIN]
    margin_candidates: List[Tuple[float, float, int, int]] = []

    for pos_idx in pos_indices:
        pos = observations[pos_idx]
        for neg_idx in neg_indices:
            if pos_idx == neg_idx:
                continue
            neg = observations[neg_idx]
            if neg.target >= pos.target:
                continue

            separation = float(np.clip(pos.target + neg.negativity, 0.0, 2.0))
            weight = (
                ONLINE_NEGATIVE_MARGIN_WEIGHT
                * float(np.sqrt(max(pos.pair_weight * neg.pair_weight, 1e-9)))
                * (0.70 + 0.30 * neg.negativity)
                * (0.35 + 0.65 * separation / 2.0)
            )
            margin_candidates.append((weight, separation, pos_idx, neg_idx))

    if len(margin_candidates) > ONLINE_MAX_NEG_MARGIN_UPDATES:
        margin_candidates.sort(key=lambda item: item[0], reverse=True)
        margin_candidates = margin_candidates[:ONLINE_MAX_NEG_MARGIN_UPDATES]

    for margin_weight, separation, pos_idx, neg_idx in margin_candidates:
        diff = observations[pos_idx].vec - observations[neg_idx].vec
        margin_target = float(np.clip(0.18 + 0.55 * separation, 0.12, 1.0))
        learner.partial_fit(diff, margin_target, weight=margin_weight)
        margin_updates += 1

    target_vec = learner.target_vector()
    raw_conf = learner.confidence()
    obs_conf = 1.0 - float(np.exp(-n_obs / 6.0))
    relation_updates = pair_updates + repel_updates + margin_updates
    pair_conf = 1.0 - float(np.exp(-relation_updates / 70.0))
    confidence = float(np.clip(raw_conf * (0.75 * obs_conf + 0.25 * pair_conf), 0.0, 1.0))
    return target_vec, confidence, learner


def parse_rank_or_status(token: str) -> int | str:
    """Parse third field as numeric rank or status label."""
    try:
        return int(token)
    except ValueError:
        status = normalize_query(token).strip("()")
        if status not in STATUS_LABELS:
            raise ValueError("Ranking must be an integer or one of: cold, tepid, far")
        return status


def infer_rank_from_status(
    status: str,
    score: float,
    score_rank_external: int,
    max_external_rank: int,
) -> int:
    """Convert status (cold/tepid/far) into an external rank estimate.

    Uses score_rank_external (from score anchor interpolation) as the primary
    signal, clamped by plausible bounds for each status label. This is tighter
    than mapping status to a fixed wide range.

    Higher rank means semantically hotter.
    """
    status = normalize_query(status)

    if status == "tepid":
        # Tepid: relatively close but outside explicit ranking.
        lo, hi = 80, 500
        if score <= 20:
            print("Note: status 'tepid' is usually above ~20 score, but accepted.")
    elif status == "cold":
        # Cold: weak positive or near-zero signal.
        lo, hi = 1, 250
        if score < 0:
            print("Note: status 'cold' is usually non-negative, but accepted.")
    else:  # far
        # Far: very weak, typically negative.
        lo, hi = 1, 100
        if score >= 0:
            print("Note: status 'far' is usually negative, but accepted.")

    base_rank = int(np.clip(score_rank_external, lo, hi))
    max_rank = min(max_external_rank, SEMANTLE_HOTTEST_RANK)
    return int(np.clip(base_rank, SEMANTLE_WEAKEST_RANK, max_rank))


def infer_status_from_score(score: float) -> str:
    """Infer Semantle status label when rank is not shown."""
    if score < 0:
        return "far"
    if score > 20:
        return "tepid"
    return "cold"


# -------------------- Clue mode scoring math --------------------
def approx_rank_from_sorted(sorted_sims: np.ndarray, sim: float) -> int:
    """Approximate internal rank from similarity against sorted candidate similarities.

    Internal rank convention:
    - rank 1: hottest candidate (corresponds to external rank 999)
    """
    ge_count = int(len(sorted_sims) - np.searchsorted(sorted_sims, sim, side="left"))
    return max(1, ge_count - 1)


def build_clue_data(
    clues: Sequence[Tuple[str, int] | Tuple[str, int, float]],
    model,
    candidate_vectors: np.ndarray,
) -> List[ClueData]:
    """Convert external clue ranks into internal similarity bands for scoring.

    Optional clue weight multiplier can be provided as a 3rd tuple element.
    """
    clue_data: List[ClueData] = []
    n = len(candidate_vectors)

    for clue in clues:
        if len(clue) == 2:
            clue_word, observed_rank_external = clue
            clue_strength = 1.0
        else:
            clue_word, observed_rank_external, clue_strength = clue

        token = resolve_gensim_token(clue_word, model)
        if token is None:
            raise ValueError(f"Clue word '{clue_word}' is not in model vocabulary")

        clue_vec = unit_vector(model, token)
        sims = candidate_vectors @ clue_vec

        observed_rank_internal = semantle_rank_to_internal(observed_rank_external, n)

        # Convert observed internal rank to the similarity value at that rank.
        desc_index = min(max(observed_rank_internal, 1), n - 1)
        kth = n - 1 - desc_index
        target_sim = float(np.partition(sims, kth)[kth])

        # Hotter clues (smaller internal ranks) get larger influence in total loss.
        weight = (1.0 / np.log2(observed_rank_internal + 2.0)) * float(clue_strength)

        clue_data.append(
            ClueData(
                word=clue_word,
                observed_rank_external=observed_rank_external,
                observed_rank_internal=observed_rank_internal,
                sims=sims,
                sorted_sims=np.sort(sims),
                target_sim=target_sim,
                weight=weight,
            )
        )

    return clue_data


def rank_space_loss(
    sims: np.ndarray,
    sorted_sims: np.ndarray,
    target_rank_internal: int,
    n: int,
) -> np.ndarray:
    """Compute per-candidate loss in log-rank space.

    Instead of measuring similarity error (which has non-uniform rank density),
    this converts each candidate's similarity to a rank and measures log-rank
    distance from the target rank. This makes the loss proportional to rank
    error regardless of where candidates sit in the similarity distribution.
    """
    candidate_ranks = n - np.searchsorted(sorted_sims, sims, side='left')
    candidate_ranks = np.clip(candidate_ranks, 1, n)
    log_pred = np.log1p(candidate_ranks.astype(np.float32))
    log_target = float(np.log1p(target_rank_internal))
    return np.abs(log_pred - log_target)


def solve_from_clues(
    clues: Sequence[Tuple[str, int] | Tuple[str, int, float]],
    model,
    candidate_vocab: Sequence[str],
    candidate_vectors: np.ndarray,
    topk: int,
) -> List[Tuple[str, float, float]]:
    """Suggest likely secret words from Semantle clues.

    Input ranks are Semantle external ranks. Returns:
    (candidate_word, score, avg_rank_error)
    """
    clue_data = build_clue_data(clues, model, candidate_vectors)
    n = len(candidate_vocab)

    total_loss = np.zeros(n, dtype=np.float32)

    # Loss in log-rank space: penalizes rank error proportionally, regardless
    # of where candidates sit in the similarity distribution.
    for clue in clue_data:
        total_loss += clue.weight * rank_space_loss(
            clue.sims, clue.sorted_sims, clue.observed_rank_internal, n)

    clue_words = {clue[0] for clue in clues}
    order = np.argsort(total_loss)

    results: List[Tuple[str, float, float]] = []

    for idx in order:
        candidate = candidate_vocab[idx]
        if candidate in clue_words:
            continue

        # Report explainability metric in internal-rank space.
        rank_errors = []
        for clue in clue_data:
            pred_rank_internal = approx_rank_from_sorted(clue.sorted_sims, float(clue.sims[idx]))
            rank_errors.append(abs(pred_rank_internal - clue.observed_rank_internal))

        avg_rank_error = float(np.mean(rank_errors))
        # Normalize by log(n) since log-rank loss has magnitude O(log(n)).
        log_n = float(np.log1p(n))
        score = 1.0 / (1.0 + float(total_loss[idx]) / max(log_n, 1.0))
        results.append((candidate, score, avg_rank_error))

        if len(results) >= topk:
            break

    return results


# -------------------- Output / CLI --------------------
def run_neighbor_query(word: str, topk: int, model) -> None:
    query = normalize_query(word)
    if not query:
        print("Please enter a non-empty word.")
        return

    try:
        results = top_k_similar(query, topk, model)
    except ValueError as exc:
        print(f"\nQuery failed: {exc}")
        return

    print(f"\nTop {topk} words similar to '{query}':")
    if not results:
        print("No similar words found.")
        return

    for rank, (candidate, similarity) in enumerate(results, start=1):
        print(f"{rank:2d}. {candidate:18s} similarity={similarity:.4f}")


def run_clue_solver(
    clues: Sequence[Tuple[str, int]],
    model,
    model_name: str,
    candidate_size: int,
    topk: int,
) -> None:
    candidate_vocab, candidate_vectors = load_or_create_candidate_matrix(
        model=model,
        model_name=model_name,
        candidate_size=candidate_size,
    )

    results = solve_from_clues(
        clues=clues,
        model=model,
        candidate_vocab=candidate_vocab,
        candidate_vectors=candidate_vectors,
        topk=topk,
    )

    print("\nSemantle clue mode")
    print(f"- model: {model_name}")
    print(f"- clues (external ranks): {', '.join(f'{w}:{r}' for w, r in clues)}")
    print(f"- candidate pool: {len(candidate_vocab)} words")

    if not results:
        print("No candidate suggestions found.")
        return

    print(f"\nTop {topk} candidate secret words:")
    for rank, (word, score, avg_err) in enumerate(results, start=1):
        print(f"{rank:2d}. {word:18s} score={score:.4f}  avg_rank_error={avg_err:.1f}")


def print_play_suggestions(
    records: Dict[str, GuessRecord],
    model,
    candidate_vocab: Sequence[str],
    candidate_vectors: np.ndarray,
    anchors: ScoreAnchors,
    max_external_rank: int,
    suggestion_count: int,
    use_online_ml: bool,
    quality_data: CandidateQualityData | None = None,
    invalid_words: set[str] | None = None,
) -> None:
    invalid_words = invalid_words or set()

    if not records:
        print("-" * 60)
        print("No guesses recorded yet.")
        print("-" * 60)
        return

    clues: List[Tuple[str, int, float]] = []
    for word, rec in records.items():
        if rec.status is None:
            # Numeric rank is a stronger clue.
            clues.append((word, rec.provided_rank_external, 1.0))
            if rec.score_rank_external != rec.provided_rank_external:
                clues.append((word, rec.score_rank_external, 0.6))
        else:
            # Status-based rank is coarse, so keep weaker weights.
            clues.append((word, rec.provided_rank_external, 0.45))
            if rec.score_rank_external != rec.provided_rank_external:
                clues.append((word, rec.score_rank_external, 0.35))

    baseline_results = solve_from_clues(
        clues=clues,
        model=model,
        candidate_vocab=candidate_vocab,
        candidate_vectors=candidate_vectors,
        topk=max(ONLINE_RERANK_POOL, suggestion_count + PLAY_SUGGESTION_POOL_BUFFER),
    )

    if not baseline_results:
        print("No suggestions available with current clues.")
        return

    pool = [item for item in baseline_results if item[0] not in records and item[0] not in invalid_words]
    if not pool:
        print("No suggestions available with current clues.")
        return

    words = [word for word, _, _ in pool]
    baseline_raw = np.asarray([score for _, score, _ in pool], dtype=np.float32)
    avg_errs = [avg_err for _, _, avg_err in pool]
    baseline_norm = zscore_sigmoid_normalize(baseline_raw)
    ml_weight = 0.0
    blended = baseline_norm.copy()
    adjusted = blended.copy()

    if use_online_ml:
        online_vec, confidence, online_learner = build_online_target_vector(
            records=records,
            model=model,
            anchors=anchors,
            max_external_rank=max_external_rank,
        )
        if online_vec is not None:
            word_to_idx = {word: idx for idx, word in enumerate(candidate_vocab)}
            indices = [word_to_idx[word] for word in words]
            pool_vectors = candidate_vectors[indices]
            ml_raw = pool_vectors @ online_vec
            ml_norm = zscore_sigmoid_normalize(ml_raw.astype(np.float32))

            # Weighted centroid ensemble: blend 75% RLS + 25% centroid for robustness.
            # The centroid is a simple weighted average of observation vectors (excluding
            # strongly negative guesses), providing a complementary signal that is less
            # sensitive to early outliers than the RLS learner.
            pos_vecs: List[np.ndarray] = []
            pos_weights: List[float] = []
            for word_rec, rec in records.items():
                token = resolve_gensim_token(word_rec, model)
                if token is None:
                    continue
                obs_target, abs_w, _, _ = build_online_observation_target(
                    rec, anchors, max_external_rank)
                if obs_target > -0.30:  # include cold but not far
                    vec = unit_vector(model, token)
                    pos_vecs.append(vec)
                    pos_weights.append(abs_w * max(obs_target + 1.0, 0.1))
            if pos_vecs:
                w_arr = np.array(pos_weights, dtype=np.float32)
                centroid = (w_arr[:, None] * np.stack(pos_vecs)).sum(axis=0)
                c_norm = float(np.linalg.norm(centroid))
                if c_norm > 1e-9:
                    centroid_vec = (centroid / c_norm).astype(np.float32)
                    centroid_raw = pool_vectors @ centroid_vec
                    centroid_norm = zscore_sigmoid_normalize(centroid_raw)
                    ml_norm = (0.75 * ml_norm + 0.25 * centroid_norm).astype(np.float32)

            ml_weight = ONLINE_ML_MIN_WEIGHT + (ONLINE_ML_MAX_WEIGHT - ONLINE_ML_MIN_WEIGHT) * confidence
            blended = ((1.0 - ml_weight) * baseline_norm + ml_weight * ml_norm).astype(np.float32)

            # Bayesian exploration bonus: boost uncertain directions in early game.
            # explore_weight decays to 0 as confidence grows, so late game is pure exploitation.
            explore_weight = max(0.0, 0.25 * (1.0 - confidence))
            if explore_weight > 0.01:
                uncertainties = online_learner.candidate_uncertainties(pool_vectors)
                uncertainty_norm = zscore_sigmoid_normalize(uncertainties)
                blended = (blended + explore_weight * uncertainty_norm).astype(np.float32)

            print()
            print(
                f"Next {suggestion_count} suggested guesses (hybrid: baseline+online, "
                f"ml_weight={ml_weight:.2f}, confidence={confidence:.2f}):"
            )
        else:
            print()
            print(f"Next {suggestion_count} suggested guesses (baseline only; insufficient signal):")
    else:
        print()
        print(f"Next {suggestion_count} suggested guesses (baseline only):")

    lemma_keys = words
    if quality_data is not None:
        vocab_idx = {word: idx for idx, word in enumerate(candidate_vocab)}
        candidate_indices = np.array([vocab_idx[word] for word in words], dtype=np.int32)
        priors = quality_data.quality_prior[candidate_indices]
        # Apply quality prior in log-odds space for principled separation.
        blended_clamped = np.clip(blended, 0.01, 0.99)
        logit = np.log(blended_clamped / (1.0 - blended_clamped))
        logit_adjusted = logit + QUALITY_PRIOR_LOGIT_STRENGTH * (priors - 0.5)
        adjusted = (1.0 / (1.0 + np.exp(-logit_adjusted))).astype(np.float32)
        lemma_keys = [str(quality_data.lemmas[idx]) for idx in candidate_indices]

    order = np.argsort(-adjusted)
    selected: List[int] = []
    seen_lemmas: set[str] = set()
    for idx in order:
        lemma = lemma_keys[int(idx)]
        if lemma in seen_lemmas:
            continue
        selected.append(int(idx))
        seen_lemmas.add(lemma)
        if len(selected) >= suggestion_count:
            break

    if len(selected) < suggestion_count:
        used = set(selected)
        for idx in order:
            i = int(idx)
            if i in used:
                continue
            selected.append(i)
            used.add(i)
            if len(selected) >= suggestion_count:
                break

    shown = 0
    for idx in selected:
        word = words[int(idx)]
        shown += 1
        print(
            f"{shown:2d}. {word:18s} score={float(adjusted[idx]):.4f} "
            f"avg_rank_error={avg_errs[int(idx)]:.1f}"
        )
        if shown >= suggestion_count:
            break

    if shown == 0:
        print("No suggestions available with current clues.")


def print_random_words(
    candidate_vocab: Sequence[str],
    records: Dict[str, GuessRecord],
    suggestion_count: int,
    invalid_words: set[str] | None = None,
) -> None:
    """Print random candidate words for exploration during play mode."""
    invalid_words = invalid_words or set()

    if suggestion_count <= 0:
        print("-" * 60)
        print("Random count must be > 0.")
        print("-" * 60)
        return

    available = [word for word in candidate_vocab if word not in records and word not in invalid_words]
    if not available:
        print("-" * 60)
        print("No random words available (all candidates already recorded).")
        print("-" * 60)
        return

    pick_count = min(suggestion_count, len(available))
    picks = random.sample(available, k=pick_count)

    print("-" * 60)
    print(f"\nRandom {pick_count} words:")
    for idx, word in enumerate(picks, start=1):
        print(f"{idx:2d}. {word}")
    print("-" * 60)


def print_play_records(records: Dict[str, GuessRecord]) -> None:
    if not records:
        print("-" * 60)
        print("No guesses recorded yet.")
        print("-" * 60)
        return

    rows = []
    for idx, (word, rec) in enumerate(
        sorted(records.items(), key=lambda item: (item[1].score, item[1].provided_rank_external), reverse=True), start=1
    ):
        rank_display = str(rec.provided_rank_external) if rec.status is None else "-"
        rows.append(
            (
                str(idx),
                word,
                f"{rec.score:.4f}",
                rank_display,
                rec.status if rec.status else "-",
            )
        )

    headers = ("#", "WORD", "SCORE", "RANK", "STATUS")
    widths = [len(h) for h in headers]
    for row in rows:
        for i, value in enumerate(row):
            widths[i] = max(widths[i], len(value))

    def fmt(row: tuple[str, ...]) -> str:
        return " | ".join(value.ljust(widths[i]) for i, value in enumerate(row))

    print("=" * 60)
    print("\nRecorded guesses:")
    print(fmt(headers))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt(row))
    print("=" * 60)


def parse_play_record(raw: str) -> Tuple[str, float, int | str] | None:
    """Parse '<word> <score> <rank_or_status>'; return None if format does not match."""
    parts = raw.split()
    if len(parts) != 3:
        return None

    word = normalize_query(parts[0])
    if not is_clean_word(word):
        raise ValueError("Invalid word format. Use alphabetic words only.")

    try:
        score = float(parts[1])
    except ValueError as exc:
        raise ValueError("Invalid score. Use a numeric similarity score.") from exc

    rank_or_status = parse_rank_or_status(parts[2])
    return word, score, rank_or_status


def build_record_from_input(
    word: str,
    score: float,
    rank_or_status: int | str,
    anchors: ScoreAnchors,
    max_external_rank: int,
) -> GuessRecord:
    """Build GuessRecord from numeric rank or status label."""
    score_rank_external = estimate_rank_from_score(
        score=score,
        anchors=anchors,
        max_external_rank=max_external_rank,
    )

    if isinstance(rank_or_status, int):
        if not (SEMANTLE_WEAKEST_RANK <= rank_or_status <= SEMANTLE_HOTTEST_RANK):
            raise ValueError("Invalid ranking. Use an integer rank between 1 and 999.")

        provided_rank_external = min(rank_or_status, min(max_external_rank, SEMANTLE_HOTTEST_RANK))
        return GuessRecord(
            score=score,
            provided_rank_external=provided_rank_external,
            score_rank_external=score_rank_external,
            status=None,
        )

    status = normalize_query(rank_or_status)
    provided_rank_external = infer_rank_from_status(
        status=status,
        score=score,
        score_rank_external=score_rank_external,
        max_external_rank=max_external_rank,
    )

    return GuessRecord(
        score=score,
        provided_rank_external=provided_rank_external,
        score_rank_external=score_rank_external,
        status=status,
    )


def run_play_mode(
    model,
    model_name: str,
    candidate_size: int,
    anchors: ScoreAnchors,
    suggestion_count: int,
    use_online_ml: bool,
) -> None:
    candidate_vocab, candidate_vectors = load_or_create_candidate_matrix(
        model=model,
        model_name=model_name,
        candidate_size=candidate_size,
    )
    quality_data = load_or_create_candidate_quality_data(
        model=model,
        model_name=model_name,
        candidate_size=candidate_size,
        candidate_vocab=candidate_vocab,
    )
    invalid_words = load_invalid_words()

    max_external_rank = SEMANTLE_HOTTEST_RANK
    records: Dict[str, GuessRecord] = {}

    print("\nPlay mode started.")
    print("=" * 60)
    print(
        "Enter guesses as: <word> <score> (auto status) or <word> <score> <rank>. "
        "Commands: suggest, random, list, invalid <word>, valid <word>, invalids, "
        "amend <old> <new> <score> [rank], remove <word>, help, quit"
    )
    print("Auto status rules when no rank is shown: far(score < 0), cold(0 < score < 20), tepid(score > 20)")
    print("Type a single word to see its top 10 similar words.")
    print("If a guess has score 100, type '<word> 100' or '<word> 100 <rank>' to end.")
    print(
        "Ranking note: higher rank means closer; rank 999 is hottest non-answer, rank 1 is the edge of top-1000."
    )
    print(f"Invalid-word memory: {len(invalid_words)} entries loaded.")
    print(f"Online learner: {'enabled' if use_online_ml else 'disabled'}\n")
    print("=" * 60)
    
    while True:
        raw = input("play> ").strip()
        if not raw:
            continue

        lower = raw.lower()

        if lower in {"quit", "exit", "q"}:
            break

        if lower in {"help", "?"}:
            print("-" * 60)
            print("Commands:")
            print("- <word> <score>                   add/update guess (auto status) and get suggestions")
            print("- <word> <score> <rank>            add/update guess with explicit numeric rank")
            print("- <word>                           show top 10 similar words")
            print("- <word> 100                       mark solved and end play mode")
            print("- amend <old> <new> <score> [rank] fix typos/mistakes")
            print("  auto status rules: far(score<0), cold(0..20), tepid(>20)")
            print("  rank note: higher rank is hotter; valid explicit rank is 1..999")
            print("- suggest [n]                      show clue+online-ml suggestions (default 5)")
            print("- random [n]                       show random words (default 5)")
            print("- list                             show recorded guesses")
            print("- invalid <word>                   add word to persistent game-invalid list")
            print("- valid <word>                     remove word from game-invalid list")
            print("- invalids                         show current game-invalid list")
            print("- clear-invalids yes               clear game-invalid list")
            print("- remove <word>                    remove a recorded guess")
            print("- quit                             exit play mode")
            print("-" * 60)
            continue

        if lower == "invalids":
            print_invalid_words(invalid_words)
            continue

        if lower.startswith("invalid "):
            parts = raw.split()
            if len(parts) != 2:
                print("-" * 60)
                print("Usage: invalid <word>")
                print("-" * 60)
                continue

            candidate = normalize_query(parts[1])
            if not is_clean_word(candidate):
                print("-" * 60)
                print("Invalid word format. Use alphabetic words only.")
                print("-" * 60)
                continue

            if candidate in invalid_words:
                print("-" * 60)
                print(f"'{candidate}' is already in invalid-word memory.")
                print("-" * 60)
                continue

            invalid_words.add(candidate)
            save_invalid_words(invalid_words)
            print("-" * 60)
            print(f"Added '{candidate}' to invalid-word memory.")
            print("-" * 60)
            continue

        if lower.startswith("valid "):
            parts = raw.split()
            if len(parts) != 2:
                print("-" * 60)
                print("Usage: valid <word>")
                print("-" * 60)
                continue

            candidate = normalize_query(parts[1])
            if not is_clean_word(candidate):
                print("-" * 60)
                print("Invalid word format. Use alphabetic words only.")
                print("-" * 60)
                continue

            if candidate not in invalid_words:
                print("-" * 60)
                print(f"'{candidate}' is not in invalid-word memory.")
                print("-" * 60)
                continue

            invalid_words.remove(candidate)
            save_invalid_words(invalid_words)
            print("-" * 60)
            print(f"Removed '{candidate}' from invalid-word memory.")
            print("-" * 60)
            continue

        if lower == "clear-invalids":
            print("-" * 60)
            print("Usage: clear-invalids yes")
            print("-" * 60)
            continue

        if lower == "clear-invalids yes":
            invalid_words.clear()
            save_invalid_words(invalid_words)
            print("-" * 60)
            print("Cleared invalid-word memory.")
            print("-" * 60)
            continue

        if lower == "suggest" or lower.startswith("suggest "):
            suggest_parts = raw.split()
            if len(suggest_parts) == 1:
                suggest_n = suggestion_count
            elif len(suggest_parts) == 2:
                try:
                    suggest_n = int(suggest_parts[1])
                except ValueError:
                    print("-" * 60)
                    print("Usage: suggest [n]")
                    print("-" * 60)
                    continue
                if suggest_n <= 0:
                    print("-" * 60)
                    print("Usage: suggest [n] with n > 0")
                    print("-" * 60)
                    continue
            else:
                print("-" * 60)
                print("Usage: suggest [n]")
                print("-" * 60)
                continue

            print_play_suggestions(
                records=records,
                model=model,
                candidate_vocab=candidate_vocab,
                candidate_vectors=candidate_vectors,
                anchors=anchors,
                max_external_rank=max_external_rank,
                suggestion_count=suggest_n,
                use_online_ml=use_online_ml,
                quality_data=quality_data,
                invalid_words=invalid_words,
            )
            continue

        if lower == "random" or lower.startswith("random "):
            random_parts = raw.split()
            if len(random_parts) == 1:
                random_n = suggestion_count
            elif len(random_parts) == 2:
                try:
                    random_n = int(random_parts[1])
                except ValueError:
                    print("-" * 60)
                    print("Usage: random [n]")
                    print("-" * 60)
                    continue
                if random_n <= 0:
                    print("-" * 60)
                    print("Usage: random [n] with n > 0")
                    print("-" * 60)
                    continue
            else:
                print("-" * 60)
                print("Usage: random [n]")
                print("-" * 60)
                continue

            print_random_words(
                candidate_vocab=candidate_vocab,
                records=records,
                suggestion_count=random_n,
                invalid_words=invalid_words,
            )
            continue

        if lower == "list":
            print_play_records(records)
            continue

        if lower.startswith("remove "):
            to_remove = normalize_query(raw.split(maxsplit=1)[1])
            if to_remove in records:
                del records[to_remove]
                print("-" * 60)
                print(f"Removed '{to_remove}'.")
                print("-" * 60)
            else:
                print("-" * 60)
                print(f"'{to_remove}' not found in records.")
                print("-" * 60)
            continue

        if lower.startswith("amend "):
            parts = raw.split()
            if len(parts) not in {4, 5}:
                print("-" * 60)
                print("Usage: amend <old_word> <new_word> <score> [rank]")
                print("-" * 60)
                continue

            old_word = normalize_query(parts[1])
            new_word = normalize_query(parts[2])

            if old_word not in records:
                print("-" * 60)
                print(f"'{old_word}' is not in recorded guesses.")
                print("-" * 60)
                continue
            if not is_clean_word(new_word):
                print("-" * 60)
                print("Invalid new word format. Use alphabetic words only.")
                print("-" * 60)
                continue
            if resolve_gensim_token(new_word, model) is None:
                print("-" * 60)
                print(f"'{new_word}' is not in the selected model vocabulary.")
                print("-" * 60)
                continue

            try:
                score = float(parts[3])
            except ValueError:
                print("-" * 60)
                print("Invalid score. Use a numeric similarity score.")
                print("-" * 60)
                continue

            if np.isclose(score, 100.0):
                print("-" * 60)
                print(f"Solved! '{new_word}' has similarity 100. Ending play mode.")
                print("=" * 60)
                break

            try:
                if len(parts) == 5:
                    rank_or_status = parse_rank_or_status(parts[4])
                else:
                    rank_or_status = infer_status_from_score(score)

                new_record = build_record_from_input(
                    word=new_word,
                    score=score,
                    rank_or_status=rank_or_status,
                    anchors=anchors,
                    max_external_rank=max_external_rank,
                )
            except ValueError as exc:
                print(str(exc))
                continue

            if old_word != new_word and new_word in records:
                print("-" * 60)
                print(f"Note: '{new_word}' already exists and will be replaced.")
                print("-" * 60)
                del records[new_word]

            del records[old_word]
            records[new_word] = new_record
            if new_word in invalid_words:
                print("-" * 60)
                print(f"Note: '{new_word}' is in invalid-word memory. Use 'valid {new_word}' if this guess is valid.")
                print("-" * 60)

            rank_display, score_rank_display = display_rank_fields(new_record)
            print("-" * 60)
            status_suffix = f" status={new_record.status}" if new_record.status else ""
            print(
                f"Amended: {old_word} -> {new_word} score={new_record.score:.4f} "
                f"rank={rank_display} score_rank={score_rank_display}{status_suffix}"
            )
            print("-" * 60)

            print_play_suggestions(
                records=records,
                model=model,
                candidate_vocab=candidate_vocab,
                candidate_vectors=candidate_vectors,
                anchors=anchors,
                max_external_rank=max_external_rank,
                suggestion_count=suggestion_count,
                use_online_ml=use_online_ml,
                quality_data=quality_data,
                invalid_words=invalid_words,
            )
            continue

        parts = raw.split()

        if len(parts) == 1:
            probe = normalize_query(parts[0])
            if not is_clean_word(probe):
                print("-" * 60)
                print("Invalid input. Use: <word> <score> or <word> <score> <rank> (or type 'help').")
                print("-" * 60)
                continue
            run_neighbor_query(probe, 10, model)
            continue

        if len(parts) == 2:
            word = normalize_query(parts[0])
            if not is_clean_word(word):
                print("-" * 60)
                print("Invalid word format. Use alphabetic words only.")
                print("-" * 60)
                continue
            if resolve_gensim_token(word, model) is None:
                print("-" * 60)
                print(f"'{word}' is not in the selected model vocabulary.")
                print("-" * 60)
                continue

            try:
                score = float(parts[1])
            except ValueError:
                print("-" * 60)
                print("Invalid score. Use a numeric similarity score.")
                print("-" * 60)
                continue

            if np.isclose(score, 100.0):
                print("-" * 60)
                print(f"Solved! '{word}' has similarity 100. Ending play mode.")
                print("-" * 60)
                break

            auto_status = infer_status_from_score(score)
            record = build_record_from_input(
                word=word,
                score=score,
                rank_or_status=auto_status,
                anchors=anchors,
                max_external_rank=max_external_rank,
            )

            records[word] = record
            if word in invalid_words:
                print("-" * 60)
                print(f"Note: '{word}' is in invalid-word memory. Use 'valid {word}' if this guess is valid.")
                print("-" * 60)
            rank_display, score_rank_display = display_rank_fields(record)
            print("-" * 60)
            print(
                f"Recorded: {word}"
            )
            print("-" * 60)

            print_play_suggestions(
                records=records,
                model=model,
                candidate_vocab=candidate_vocab,
                candidate_vectors=candidate_vectors,
                anchors=anchors,
                max_external_rank=max_external_rank,
                suggestion_count=suggestion_count,
                use_online_ml=use_online_ml,
                quality_data=quality_data,
                invalid_words=invalid_words,
            )
            continue

        try:
            parsed = parse_play_record(raw)
        except ValueError as exc:
            print(str(exc))
            continue

        if parsed is None:
            print("-" * 60)
            print("Invalid input. Use: <word> <score> or <word> <score> <rank> (or type 'help').")
            print("-" * 60)
            continue

        word, score, rank_or_status = parsed

        if resolve_gensim_token(word, model) is None:
            print("-" * 60)
            print(f"'{word}' is not in the selected model vocabulary.")
            print("-" * 60)
            continue

        if np.isclose(score, 100.0):
            print("-" * 60)
            print(f"Solved! '{word}' has similarity 100. Ending play mode.")
            print("-" * 60)
            break

        try:
            record = build_record_from_input(
                word=word,
                score=score,
                rank_or_status=rank_or_status,
                anchors=anchors,
                max_external_rank=max_external_rank,
            )
        except ValueError as exc:
            print(str(exc))
            continue

        records[word] = record
        if word in invalid_words:
            print("-" * 60)
            print(f"Note: '{word}' is in invalid-word memory. Use 'valid {word}' if this guess is valid.")
            print("-" * 60)

        rank_display, score_rank_display = display_rank_fields(record)
        status_suffix = f" status={record.status}" if record.status else ""
        print("-" * 60)
        print(
            f"Recorded: {word} score={record.score:.4f} rank={rank_display} "
            f"score_rank={score_rank_display}{status_suffix}"
        )
        print("-" * 60)

        print_play_suggestions(
            records=records,
            model=model,
            candidate_vocab=candidate_vocab,
            candidate_vectors=candidate_vectors,
            anchors=anchors,
            max_external_rank=max_external_rank,
            suggestion_count=suggestion_count,
            use_online_ml=use_online_ml,
            quality_data=quality_data,
            invalid_words=invalid_words,
        )


# -------------------- Argument parsing --------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Semantle helper with a single embedding-based approach."
    )
    parser.add_argument("--word", type=str, help="Query word for neighbor suggestions.")
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK, help="How many results to return.")
    parser.add_argument(
        "--clue",
        action="append",
        default=[],
        help="Semantle clue in WORD:RANK format (rank 1..999, higher is closer). Repeat for multiple clues.",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Interactive play mode with score anchors and guess logging.",
    )
    parser.add_argument(
        "--suggestions",
        type=int,
        default=DEFAULT_PLAY_SUGGESTIONS,
        help="Number of next-guess suggestions in play mode.",
    )
    parser.add_argument(
        "--no-online-ml",
        action="store_true",
        help="Disable online learner blending in play-mode suggestions.",
    )
    parser.add_argument(
        "--top999-score",
        "--top2-score",
        dest="top2_score",
        type=float,
        help="Today's nearest non-answer score (Semantle rank 999).",
    )
    parser.add_argument(
        "--top990-score",
        "--top10-score",
        dest="top10_score",
        type=float,
        help="Today's 10th-nearest score (Semantle rank 990).",
    )
    parser.add_argument(
        "--top1-score",
        "--top1000-score",
        dest="top1000_score",
        type=float,
        help="Today's weakest ranked score still in top-1000 (Semantle rank 1).",
    )
    parser.add_argument(
        "--gensim-model",
        type=str,
        default=DEFAULT_GENSIM_MODEL,
        help=(
            "gensim model name. Default uses word2vec-google-news-300 vectors. "
            "For a smaller model use glove-wiki-gigaword-300."
        ),
    )
    parser.add_argument(
        "--candidate-size",
        type=int,
        default=DEFAULT_CANDIDATE_SIZE,
        help="Candidate pool size used by clue/play mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.topk <= 0:
        raise ValueError("--topk must be > 0")
    if args.suggestions <= 0:
        raise ValueError("--suggestions must be > 0")
    if args.candidate_size < 5_000:
        raise ValueError("--candidate-size should be at least 5000")

    if args.play and (args.word or args.clue):
        raise ValueError("Use --play by itself (do not combine with --word or --clue)")
    if args.word and args.clue:
        raise ValueError("Use either --word or --clue mode, not both in the same run")

    model = load_gensim_model(args.gensim_model)

    if args.play:
        anchors = get_score_anchors_from_args_or_prompt(args)
        run_play_mode(
            model=model,
            model_name=args.gensim_model,
            candidate_size=args.candidate_size,
            anchors=anchors,
            suggestion_count=args.suggestions,
            use_online_ml=not args.no_online_ml,
        )
        return

    if args.clue:
        clues = parse_clues(args.clue)
        run_clue_solver(
            clues=clues,
            model=model,
            model_name=args.gensim_model,
            candidate_size=args.candidate_size,
            topk=args.topk,
        )
        return

    if args.word:
        run_neighbor_query(args.word, args.topk, model)
        return

    print("Interactive mode (neighbor suggestions). Type a word. Type 'quit' to exit.")
    while True:
        query = input("> ").strip()
        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            break
        run_neighbor_query(query, args.topk, model)


if __name__ == "__main__":
    main()
