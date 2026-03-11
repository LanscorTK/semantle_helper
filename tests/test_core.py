"""Unit tests for pure functions in semantle_helper.py that require no model loading."""

import numpy as np
import pytest

from semantle_helper import (
    SEMANTLE_HOTTEST_RANK,
    SEMANTLE_WEAKEST_RANK,
    GuessRecord,
    ScoreAnchors,
    build_online_observation_target,
    compute_quality_prior,
    estimate_rank_from_score,
    guess_base_forms,
    infer_rank_from_status,
    is_clean_word,
    minmax_normalize,
    rank_space_loss,
    zscore_sigmoid_normalize,
    negativity_strength_from_score,
    normalize_query,
    parse_clues,
    parse_rank_or_status,
    rank_to_unit_target,
    safe_name,
    score_to_unit_target,
    semantle_rank_to_internal,
    status_to_unit_target,
    validate_score_anchors,
)

# ---- Shared fixtures ----

@pytest.fixture
def anchors():
    return ScoreAnchors(top2=52.0, top10=48.0, top1000=10.0)


# ---- normalize_query ----

class TestNormalizeQuery:
    def test_strips_whitespace(self):
        assert normalize_query("  hello  ") == "hello"

    def test_lowercases(self):
        assert normalize_query("Ocean") == "ocean"

    def test_combined(self):
        assert normalize_query("  RIVER  ") == "river"


# ---- is_clean_word ----

class TestIsCleanWord:
    def test_simple_word(self):
        assert is_clean_word("ocean") is True

    def test_single_char_rejected(self):
        assert is_clean_word("a") is False

    def test_two_char_accepted(self):
        assert is_clean_word("go") is True

    def test_number_rejected(self):
        assert is_clean_word("hello123") is False

    def test_hyphen_rejected(self):
        assert is_clean_word("well-known") is False

    def test_too_long_rejected(self):
        assert is_clean_word("a" * 25) is False

    def test_max_length_accepted(self):
        assert is_clean_word("a" * 24) is True


# ---- safe_name ----

class TestSafeName:
    def test_clean_passthrough(self):
        assert safe_name("word2vec") == "word2vec"

    def test_replaces_special(self):
        assert safe_name("word2vec-google-news-300") == "word2vec_google_news_300"


# ---- guess_base_forms ----

class TestGuessBaseForms:
    def test_running(self):
        bases = guess_base_forms("running")
        assert "run" in bases
        assert "runne" in bases or "runn" in bases

    def test_flies(self):
        bases = guess_base_forms("flies")
        assert "fly" in bases

    def test_played(self):
        bases = guess_base_forms("played")
        assert "play" in bases

    def test_boxes(self):
        bases = guess_base_forms("boxes")
        assert "box" in bases

    def test_cats(self):
        bases = guess_base_forms("cats")
        assert "cat" in bases

    def test_short_word_no_forms(self):
        # Too short to trigger any rule
        bases = guess_base_forms("go")
        assert bases == []

    def test_no_duplicates(self):
        bases = guess_base_forms("running")
        assert len(bases) == len(set(bases))

    def test_original_not_in_output(self):
        bases = guess_base_forms("running")
        assert "running" not in bases


# ---- semantle_rank_to_internal ----

class TestSemantleRankToInternal:
    def test_hottest_rank_maps_to_1(self):
        result = semantle_rank_to_internal(999, 50000)
        assert result == 1

    def test_weakest_rank_maps_to_max(self):
        result = semantle_rank_to_internal(1, 50000)
        assert result == 50000

    def test_mid_rank(self):
        result = semantle_rank_to_internal(500, 50000)
        assert 1 <= result <= 50000

    def test_monotonic_decreasing(self):
        # Higher external rank (hotter) -> lower internal rank
        results = [semantle_rank_to_internal(r, 50000) for r in range(1, 1000)]
        for i in range(len(results) - 1):
            assert results[i] >= results[i + 1]

    def test_small_max_internal(self):
        result = semantle_rank_to_internal(500, 1)
        assert result == 1


# ---- estimate_rank_from_score ----

class TestEstimateRankFromScore:
    def test_high_score_returns_max_rank(self, anchors):
        rank = estimate_rank_from_score(55.0, anchors, SEMANTLE_HOTTEST_RANK)
        assert rank == SEMANTLE_HOTTEST_RANK

    def test_lowest_anchor_returns_low_rank(self, anchors):
        rank = estimate_rank_from_score(10.0, anchors, SEMANTLE_HOTTEST_RANK)
        assert rank <= 10

    def test_below_lowest_anchor(self, anchors):
        rank = estimate_rank_from_score(-5.0, anchors, SEMANTLE_HOTTEST_RANK)
        assert rank >= SEMANTLE_WEAKEST_RANK

    def test_monotonic(self, anchors):
        scores = [-10, 0, 10, 20, 30, 40, 48, 52]
        ranks = [estimate_rank_from_score(s, anchors, SEMANTLE_HOTTEST_RANK) for s in scores]
        for i in range(len(ranks) - 1):
            assert ranks[i] <= ranks[i + 1], f"Non-monotonic at scores {scores[i]}->{scores[i+1]}"

    def test_range_valid(self, anchors):
        for score in [-20, 0, 10, 30, 50, 55]:
            rank = estimate_rank_from_score(score, anchors, SEMANTLE_HOTTEST_RANK)
            assert SEMANTLE_WEAKEST_RANK <= rank <= SEMANTLE_HOTTEST_RANK


# ---- rank_to_unit_target ----

class TestRankToUnitTarget:
    def test_hottest_rank(self):
        val = rank_to_unit_target(999)
        assert abs(val - 1.0) < 0.01

    def test_weakest_rank(self):
        val = rank_to_unit_target(1)
        assert abs(val - (-1.0)) < 0.01

    def test_mid_rank(self):
        val = rank_to_unit_target(500)
        assert -1.0 <= val <= 1.0
        assert abs(val) < 0.1  # roughly near 0

    def test_range(self):
        for r in [1, 100, 500, 900, 999]:
            val = rank_to_unit_target(r)
            assert -1.0 <= val <= 1.0


# ---- status_to_unit_target ----

class TestStatusToUnitTarget:
    def test_far(self):
        assert status_to_unit_target("far") == -0.65

    def test_cold(self):
        assert status_to_unit_target("cold") == -0.15

    def test_tepid(self):
        assert status_to_unit_target("tepid") == 0.35

    def test_case_insensitive(self):
        assert status_to_unit_target("FAR") == -0.65


# ---- negativity_strength_from_score ----

class TestNegativityStrength:
    def test_high_score_zero_negativity(self, anchors):
        neg = negativity_strength_from_score(50.0, anchors)
        assert neg < 0.01

    def test_negative_score_high_negativity(self, anchors):
        neg = negativity_strength_from_score(-20.0, anchors)
        assert neg > 0.5

    def test_monotonic_decreasing(self, anchors):
        scores = [50, 30, 10, 0, -10, -20]
        negs = [negativity_strength_from_score(s, anchors) for s in scores]
        for i in range(len(negs) - 1):
            assert negs[i] <= negs[i + 1]

    def test_range(self, anchors):
        for s in [-30, -10, 0, 10, 30, 50]:
            neg = negativity_strength_from_score(s, anchors)
            assert 0.0 <= neg <= 1.0


# ---- validate_score_anchors ----

class TestValidateScoreAnchors:
    def test_valid_anchors(self):
        validate_score_anchors(ScoreAnchors(top2=52.0, top10=48.0, top1000=10.0))

    def test_invalid_ordering(self):
        with pytest.raises(ValueError):
            validate_score_anchors(ScoreAnchors(top2=10.0, top10=48.0, top1000=52.0))

    def test_equal_values_invalid(self):
        with pytest.raises(ValueError):
            validate_score_anchors(ScoreAnchors(top2=50.0, top10=50.0, top1000=10.0))

    def test_too_high_top2(self):
        with pytest.raises(ValueError, match="too high"):
            validate_score_anchors(ScoreAnchors(top2=99.5, top10=48.0, top1000=10.0))

    def test_too_narrow_range(self):
        with pytest.raises(ValueError, match="too narrow"):
            validate_score_anchors(ScoreAnchors(top2=12.0, top10=11.0, top1000=10.0))


# ---- parse_clues ----

class TestParseClues:
    def test_single_clue(self):
        result = parse_clues(["ocean:500"])
        assert result == [("ocean", 500)]

    def test_multiple_clues(self):
        result = parse_clues(["ocean:500", "river:300"])
        assert len(result) == 2

    def test_deduplicates(self):
        result = parse_clues(["ocean:500", "ocean:300"])
        assert len(result) == 1

    def test_invalid_format(self):
        with pytest.raises(ValueError):
            parse_clues(["ocean500"])

    def test_invalid_rank(self):
        with pytest.raises(ValueError):
            parse_clues(["ocean:abc"])

    def test_rank_out_of_range(self):
        with pytest.raises(ValueError):
            parse_clues(["ocean:1500"])

    def test_empty(self):
        with pytest.raises(ValueError):
            parse_clues([])


# ---- parse_rank_or_status ----

class TestParseRankOrStatus:
    def test_numeric(self):
        assert parse_rank_or_status("500") == 500

    def test_cold(self):
        assert parse_rank_or_status("cold") == "cold"

    def test_tepid(self):
        assert parse_rank_or_status("tepid") == "tepid"

    def test_far(self):
        assert parse_rank_or_status("far") == "far"

    def test_parenthesized(self):
        assert parse_rank_or_status("(cold)") == "cold"

    def test_case_insensitive(self):
        assert parse_rank_or_status("COLD") == "cold"

    def test_invalid(self):
        with pytest.raises(ValueError):
            parse_rank_or_status("hot")


# ---- infer_rank_from_status ----

class TestInferRankFromStatus:
    def test_tepid_range(self):
        rank = infer_rank_from_status("tepid", 25.0, 300, SEMANTLE_HOTTEST_RANK)
        assert 80 <= rank <= 500

    def test_cold_range(self):
        rank = infer_rank_from_status("cold", 5.0, 100, SEMANTLE_HOTTEST_RANK)
        assert 1 <= rank <= 250

    def test_far_range(self):
        rank = infer_rank_from_status("far", -10.0, 50, SEMANTLE_HOTTEST_RANK)
        assert 1 <= rank <= 100

    def test_uses_score_rank_as_primary(self):
        # score_rank_external=200 is within tepid bounds, so should be used directly
        rank = infer_rank_from_status("tepid", 25.0, 200, SEMANTLE_HOTTEST_RANK)
        assert rank == 200

    def test_clamps_to_status_upper_bound(self):
        # score_rank_external=600 exceeds tepid upper bound of 500
        rank = infer_rank_from_status("tepid", 25.0, 600, SEMANTLE_HOTTEST_RANK)
        assert rank == 500

    def test_always_within_bounds(self):
        for status in ("far", "cold", "tepid"):
            rank = infer_rank_from_status(status, 10.0, 500, SEMANTLE_HOTTEST_RANK)
            assert SEMANTLE_WEAKEST_RANK <= rank <= SEMANTLE_HOTTEST_RANK


# ---- compute_quality_prior ----

class TestComputeQualityPrior:
    def test_baseline_high_freq(self):
        prior = compute_quality_prior(is_inflected=False, is_proper_like=False, zipf=5.6)
        assert 0.9 <= prior <= 1.0

    def test_inflected_penalty(self):
        base = compute_quality_prior(False, False, 5.0)
        inflected = compute_quality_prior(True, False, 5.0)
        assert inflected < base

    def test_proper_like_penalty(self):
        base = compute_quality_prior(False, False, 5.0)
        proper = compute_quality_prior(False, True, 5.0)
        assert proper < base

    def test_both_penalties_stack(self):
        base = compute_quality_prior(False, False, 5.0)
        both = compute_quality_prior(True, True, 5.0)
        assert both < base * 0.82  # at least inflected penalty applied

    def test_low_freq_lower_prior(self):
        high = compute_quality_prior(False, False, 6.0)
        low = compute_quality_prior(False, False, 2.0)
        assert low < high

    def test_range(self):
        for zipf in [1.0, 3.0, 5.0, 7.0]:
            for inf in [True, False]:
                for prop in [True, False]:
                    prior = compute_quality_prior(inf, prop, zipf)
                    assert 0.20 <= prior <= 1.0


# ---- build_online_observation_target ----

class TestBuildOnlineObservationTarget:
    def test_ranked_record(self, anchors):
        record = GuessRecord(score=50.0, provided_rank_external=900, score_rank_external=890)
        target, abs_w, pair_w, neg = build_online_observation_target(record, anchors, SEMANTLE_HOTTEST_RANK)
        assert -1.0 <= target <= 1.0
        assert abs_w > 0
        assert pair_w > 0
        assert neg >= 0

    def test_status_record(self, anchors):
        record = GuessRecord(score=-5.0, provided_rank_external=50, score_rank_external=50, status="far")
        target, abs_w, pair_w, neg = build_online_observation_target(record, anchors, SEMANTLE_HOTTEST_RANK)
        assert -1.0 <= target <= 1.0
        assert target < 0  # far should produce negative target
        assert neg > 0  # negative score should have negativity

    def test_status_target_not_shifted_by_negativity(self, anchors):
        """Status target should be a pure blend of status + score targets, no negativity subtraction."""
        record = GuessRecord(score=-20.0, provided_rank_external=10, score_rank_external=10, status="far")
        target, _, _, neg = build_online_observation_target(record, anchors, SEMANTLE_HOTTEST_RANK)
        assert neg > 0.3  # confirm this is a high-negativity case
        # Target should equal the blend of status_to_unit_target("far") and score_to_unit_target
        from semantle_helper import (
            ONLINE_STATUS_SCORE_WEIGHT,
            ONLINE_STATUS_STATUS_WEIGHT,
            score_to_unit_target,
            status_to_unit_target,
        )
        expected = (
            ONLINE_STATUS_STATUS_WEIGHT * status_to_unit_target("far")
            + ONLINE_STATUS_SCORE_WEIGHT * score_to_unit_target(-20.0, anchors, SEMANTLE_HOTTEST_RANK)
        )
        expected = float(np.clip(expected, -1.0, 1.0))
        assert abs(target - expected) < 1e-6, f"target={target}, expected={expected}"

    def test_status_far_highly_negative_weight_increases(self, anchors):
        """More negative scores should produce higher weights for status-based guesses."""
        mild = GuessRecord(score=-3.0, provided_rank_external=30, score_rank_external=30, status="far")
        harsh = GuessRecord(score=-20.0, provided_rank_external=10, score_rank_external=10, status="far")
        _, abs_w_mild, _, _ = build_online_observation_target(mild, anchors, SEMANTLE_HOTTEST_RANK)
        _, abs_w_harsh, _, _ = build_online_observation_target(harsh, anchors, SEMANTLE_HOTTEST_RANK)
        assert abs_w_harsh > abs_w_mild

    def test_hot_vs_cold_target_ordering(self, anchors):
        hot = GuessRecord(score=50.0, provided_rank_external=900, score_rank_external=890)
        cold = GuessRecord(score=5.0, provided_rank_external=50, score_rank_external=60)
        t_hot, _, _, _ = build_online_observation_target(hot, anchors, SEMANTLE_HOTTEST_RANK)
        t_cold, _, _, _ = build_online_observation_target(cold, anchors, SEMANTLE_HOTTEST_RANK)
        assert t_hot > t_cold


# ---- minmax_normalize ----

class TestMinmaxNormalize:
    def test_basic(self):
        arr = np.array([0.0, 5.0, 10.0])
        result = minmax_normalize(arr)
        np.testing.assert_allclose(result, [0.0, 0.5, 1.0], atol=1e-6)

    def test_flat_array(self):
        arr = np.array([5.0, 5.0, 5.0])
        result = minmax_normalize(arr)
        np.testing.assert_allclose(result, [0.5, 0.5, 0.5], atol=1e-6)

    def test_empty(self):
        arr = np.array([])
        result = minmax_normalize(arr)
        assert len(result) == 0


# ---- zscore_sigmoid_normalize ----

class TestZscoreSigmoidNormalize:
    def test_preserves_spread(self):
        """Clear leader should keep wider gap than uncertain ranking."""
        clear = np.array([0.95, 0.50, 0.30])
        uncertain = np.array([0.55, 0.50, 0.45])
        norm_clear = zscore_sigmoid_normalize(clear)
        norm_uncertain = zscore_sigmoid_normalize(uncertain)
        gap_clear = float(norm_clear[0] - norm_clear[1])
        gap_uncertain = float(norm_uncertain[0] - norm_uncertain[1])
        assert gap_clear > gap_uncertain

    def test_flat_array(self):
        arr = np.array([5.0, 5.0, 5.0])
        result = zscore_sigmoid_normalize(arr)
        np.testing.assert_allclose(result, [0.5, 0.5, 0.5], atol=1e-6)

    def test_single_element(self):
        arr = np.array([42.0])
        result = zscore_sigmoid_normalize(arr)
        assert abs(float(result[0]) - 0.5) < 0.01

    def test_empty(self):
        arr = np.array([])
        result = zscore_sigmoid_normalize(arr)
        assert len(result) == 0

    def test_output_in_zero_one(self):
        arr = np.array([-10.0, 0.0, 5.0, 100.0])
        result = zscore_sigmoid_normalize(arr)
        assert np.all(result > 0.0) and np.all(result < 1.0)

    def test_monotonic(self):
        arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = zscore_sigmoid_normalize(arr)
        for i in range(len(result) - 1):
            assert result[i] < result[i + 1]


# ---- rank_space_loss ----

class TestRankSpaceLoss:
    def test_exact_rank_zero_loss(self):
        """Candidate at the target rank should have near-zero loss."""
        n = 1000
        sorted_sims = np.linspace(0.0, 1.0, n)  # ascending
        target_rank = 100  # internal rank 100 = 100th from the top
        # Similarity at internal rank 100 = sorted_sims[n - 100] = sorted_sims[900]
        target_sim = sorted_sims[n - target_rank]
        sims = np.array([target_sim])
        loss = rank_space_loss(sims, sorted_sims, target_rank, n)
        assert float(loss[0]) < 0.1  # near zero

    def test_hot_clue_sensitive_to_rank_diff(self):
        """Near the top (hot clue), similar similarities map to very different ranks."""
        n = 1000
        # Dense distribution near top: many candidates with similar similarity
        sorted_sims = np.concatenate([
            np.linspace(0.0, 0.8, 900),
            np.linspace(0.8, 1.0, 100),  # top 100 packed in 0.8-1.0
        ])
        target_rank = 10  # hot clue, internal rank 10
        # Two candidates with tiny sim difference but big rank difference
        sim_at_rank10 = sorted_sims[n - 10]
        sim_at_rank110 = sorted_sims[n - 110]
        sims = np.array([sim_at_rank10, sim_at_rank110])
        losses = rank_space_loss(sims, sorted_sims, target_rank, n)
        # Despite small sim diff, rank-space loss should differentiate them
        assert float(losses[1]) > float(losses[0]) + 0.5

    def test_cold_clue_robust_to_small_rank_diff(self):
        """For a cold clue (low rank), small rank differences produce small loss."""
        n = 1000
        sorted_sims = np.linspace(0.0, 1.0, n)
        target_rank = 500
        sim_at_target = sorted_sims[n - 500]
        sim_at_nearby = sorted_sims[n - 520]  # 20 ranks away
        sims = np.array([sim_at_target, sim_at_nearby])
        losses = rank_space_loss(sims, sorted_sims, target_rank, n)
        # Loss for nearby rank should be small
        assert float(losses[1]) < 0.2

    def test_all_nonnegative(self):
        n = 100
        sorted_sims = np.linspace(0.0, 1.0, n)
        sims = np.random.rand(50).astype(np.float32)
        losses = rank_space_loss(sims, sorted_sims, 30, n)
        assert np.all(losses >= 0.0)


# ---- Log-odds quality prior ----

class TestLogOddsQualityPrior:
    def test_wider_separation_than_multiplicative(self):
        """Log-odds prior should create wider gap between high and low prior candidates."""
        from semantle_helper import QUALITY_PRIOR_LOGIT_STRENGTH
        blended_score = 0.6
        prior_high = 1.0
        prior_low = 0.3

        # Log-odds approach
        logit = np.log(blended_score / (1.0 - blended_score))
        adj_high = 1.0 / (1.0 + np.exp(-(logit + QUALITY_PRIOR_LOGIT_STRENGTH * (prior_high - 0.5))))
        adj_low = 1.0 / (1.0 + np.exp(-(logit + QUALITY_PRIOR_LOGIT_STRENGTH * (prior_low - 0.5))))
        logodds_gap = float(adj_high - adj_low)

        # Old multiplicative approach
        from semantle_helper import QUALITY_PRIOR_BLEND_BASE, QUALITY_PRIOR_BLEND_SPAN
        mult_high = blended_score * (QUALITY_PRIOR_BLEND_BASE + QUALITY_PRIOR_BLEND_SPAN * prior_high)
        mult_low = blended_score * (QUALITY_PRIOR_BLEND_BASE + QUALITY_PRIOR_BLEND_SPAN * prior_low)
        mult_gap = float(mult_high - mult_low)

        assert logodds_gap > mult_gap

    def test_preserves_ordering(self):
        """Higher prior should always produce higher adjusted score."""
        from semantle_helper import QUALITY_PRIOR_LOGIT_STRENGTH
        for blended in [0.3, 0.5, 0.7, 0.9]:
            clamped = np.clip(blended, 0.01, 0.99)
            logit = np.log(clamped / (1.0 - clamped))
            adj_high = 1.0 / (1.0 + np.exp(-(logit + QUALITY_PRIOR_LOGIT_STRENGTH * (1.0 - 0.5))))
            adj_low = 1.0 / (1.0 + np.exp(-(logit + QUALITY_PRIOR_LOGIT_STRENGTH * (0.3 - 0.5))))
            assert adj_high > adj_low
