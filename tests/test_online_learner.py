"""Tests for OnlineTargetLearner and build_online_target_vector using synthetic vectors."""

import numpy as np
import pytest

from semantle_helper import (
    GuessRecord,
    OnlineObservation,
    OnlineTargetLearner,
    ScoreAnchors,
    build_online_target_vector,
)


# ---- OnlineTargetLearner unit tests ----

class TestOnlineTargetLearner:
    def test_initial_confidence_zero(self):
        learner = OnlineTargetLearner(dim=3)
        assert learner.confidence() == 0.0

    def test_initial_target_none(self):
        learner = OnlineTargetLearner(dim=3)
        assert learner.target_vector() is None

    def test_single_observation(self):
        learner = OnlineTargetLearner(dim=3)
        x = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        learner.partial_fit(x, 1.0, weight=1.0)
        vec = learner.target_vector()
        assert vec is not None
        # Should point roughly in x direction
        assert vec[0] > 0.5

    def test_converges_to_known_target(self):
        """Multiple observations pointing toward [0, 1, 0] should converge there."""
        np.random.seed(42)
        learner = OnlineTargetLearner(dim=3)
        target = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        for _ in range(20):
            x = np.random.randn(3).astype(np.float32)
            x /= np.linalg.norm(x)
            y = float(x @ target)
            learner.partial_fit(x, y, weight=1.0)

        vec = learner.target_vector()
        assert vec is not None
        similarity = float(vec @ target)
        assert similarity > 0.8, f"Expected convergence toward target, got similarity={similarity}"

    def test_confidence_increases_with_observations(self):
        learner = OnlineTargetLearner(dim=3)
        confs = [learner.confidence()]
        for i in range(10):
            x = np.random.randn(3).astype(np.float32)
            x /= np.linalg.norm(x)
            learner.partial_fit(x, 0.5, weight=1.0)
            confs.append(learner.confidence())
        assert confs[-1] > confs[0]

    def test_reset(self):
        learner = OnlineTargetLearner(dim=3)
        learner.partial_fit(np.array([1, 0, 0], dtype=np.float32), 1.0)
        assert learner.confidence() > 0
        learner.reset()
        assert learner.confidence() == 0.0
        assert learner.target_vector() is None

    def test_zero_weight_ignored(self):
        learner = OnlineTargetLearner(dim=3)
        learner.partial_fit(np.array([1, 0, 0], dtype=np.float32), 1.0, weight=0.0)
        assert learner.update_count == 0

    def test_high_ridge_early_conservative(self):
        """High ridge (early game) should produce a more conservative estimate."""
        np.random.seed(99)
        target = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        x1 = np.array([0.3, 0.7, 0.0], dtype=np.float32)
        x1 /= np.linalg.norm(x1)

        high_ridge = OnlineTargetLearner(dim=3, ridge_lambda=6.0)
        low_ridge = OnlineTargetLearner(dim=3, ridge_lambda=0.3)
        for learner in [high_ridge, low_ridge]:
            learner.partial_fit(x1, float(x1 @ target), weight=1.0)

        vec_high = high_ridge.target_vector()
        vec_low = low_ridge.target_vector()
        assert vec_high is not None and vec_low is not None
        # High ridge → closer to prior (less movement), lower similarity to target
        sim_high = float(vec_high @ target)
        sim_low = float(vec_low @ target)
        # Low ridge should move more aggressively toward the observation
        assert sim_low >= sim_high - 0.05  # low ridge at least as close

    def test_low_ridge_late_precise(self):
        """With many observations, low ridge should converge more precisely."""
        np.random.seed(42)
        target = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        adaptive_ridge = OnlineTargetLearner(dim=3, ridge_lambda=0.5)  # late-game
        fixed_ridge = OnlineTargetLearner(dim=3, ridge_lambda=2.0)

        for _ in range(30):
            x = np.random.randn(3).astype(np.float32)
            x /= np.linalg.norm(x)
            y = float(x @ target)
            adaptive_ridge.partial_fit(x, y, weight=1.0)
            fixed_ridge.partial_fit(x, y, weight=1.0)

        vec_adaptive = adaptive_ridge.target_vector()
        vec_fixed = fixed_ridge.target_vector()
        assert vec_adaptive is not None and vec_fixed is not None
        sim_adaptive = float(vec_adaptive @ target)
        sim_fixed = float(vec_fixed @ target)
        assert sim_adaptive > 0.85
        assert sim_adaptive >= sim_fixed - 0.02  # adaptive should be at least as good

    def test_uncertainty_lower_along_observed(self):
        """Uncertainty should be lower along observed directions."""
        learner = OnlineTargetLearner(dim=3, ridge_lambda=2.0)
        x = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        learner.partial_fit(x, 1.0, weight=1.0)

        X = np.array([
            [1.0, 0.0, 0.0],  # observed direction
            [0.0, 1.0, 0.0],  # unobserved direction
        ], dtype=np.float32)
        uncertainties = learner.candidate_uncertainties(X)
        assert uncertainties[0] < uncertainties[1]

    def test_uncertainties_vectorized_matches_scalar(self):
        """Batch uncertainties should match computing one at a time."""
        np.random.seed(42)
        learner = OnlineTargetLearner(dim=3, ridge_lambda=2.0)
        for _ in range(5):
            x = np.random.randn(3).astype(np.float32)
            x /= np.linalg.norm(x)
            learner.partial_fit(x, float(np.random.randn()), weight=1.0)

        X = np.random.randn(10, 3).astype(np.float32)
        batch = learner.candidate_uncertainties(X)
        for i in range(len(X)):
            scalar = float(X[i] @ learner.a_inv @ X[i])
            np.testing.assert_allclose(batch[i], scalar, atol=1e-5)


# ---- build_online_target_vector with synthetic model ----

class FakeModel:
    """Minimal mock of gensim KeyedVectors for testing build_online_target_vector."""

    def __init__(self, word_vectors: dict):
        self._vectors = word_vectors
        self.key_to_index = {w: i for i, w in enumerate(word_vectors)}
        self.vector_size = len(next(iter(word_vectors.values())))

    def get_vector(self, word):
        return self._vectors[word]


def _make_unit(v):
    v = np.array(v, dtype=np.float32)
    return v / np.linalg.norm(v)


class TestBuildOnlineTargetVector:
    @pytest.fixture
    def anchors(self):
        return ScoreAnchors(top2=52.0, top10=48.0, top1000=10.0)

    def test_converges_with_good_signals(self, anchors):
        """With high-scoring guesses near a known direction, learner should converge."""
        target_dir = _make_unit([0, 1, 0])
        # Words close to target get high scores/ranks
        model = FakeModel({
            "near1": _make_unit([0.1, 0.9, 0.0]),
            "near2": _make_unit([-0.1, 0.85, 0.15]),
            "far1": _make_unit([0.9, -0.1, 0.0]),
            "far2": _make_unit([0.0, -0.1, 0.9]),
        })
        records = {
            "near1": GuessRecord(score=50.0, provided_rank_external=900, score_rank_external=890),
            "near2": GuessRecord(score=48.5, provided_rank_external=850, score_rank_external=840),
            "far1": GuessRecord(score=-5.0, provided_rank_external=50, score_rank_external=50, status="far"),
            "far2": GuessRecord(score=2.0, provided_rank_external=80, score_rank_external=80, status="cold"),
        }
        vec, conf, _ = build_online_target_vector(records, model, anchors, 999)
        assert vec is not None
        sim = float(vec @ target_dir)
        assert sim > 0.5, f"Expected convergence, got similarity={sim}"
        assert conf > 0

    def test_all_low_scores_produces_result(self, anchors):
        """Even when all guesses are low-scoring, learner should produce something."""
        model = FakeModel({
            "word1": _make_unit([1, 0, 0]),
            "word2": _make_unit([0, 1, 0]),
            "word3": _make_unit([0, 0, 1]),
            "word4": _make_unit([-1, 0, 0]),
        })
        records = {
            "word1": GuessRecord(score=-5.0, provided_rank_external=20, score_rank_external=20, status="far"),
            "word2": GuessRecord(score=-3.0, provided_rank_external=30, score_rank_external=30, status="far"),
            "word3": GuessRecord(score=2.0, provided_rank_external=60, score_rank_external=60, status="cold"),
            "word4": GuessRecord(score=-10.0, provided_rank_external=10, score_rank_external=10, status="far"),
        }
        vec, conf, _ = build_online_target_vector(records, model, anchors, 999)
        # Should at least produce a vector (even if low confidence)
        assert vec is not None

    def test_all_low_scores_prefers_least_bad_direction(self, anchors):
        """When all scores are low, the learner should still prefer the 'least bad' direction.

        This is the key regression test for the low-score bug (commit 17602f7).
        The target is [0, 1, 0]. The 'cold' guess (word3) is closest to it.
        The learner should produce a vector that has higher similarity to word3's direction
        than to the 'far' guesses' directions.
        """
        target_dir = _make_unit([0, 1, 0])
        model = FakeModel({
            "word1": _make_unit([1, 0, 0]),       # far from target
            "word2": _make_unit([0, 0, 1]),        # far from target
            "word3": _make_unit([0.1, 0.8, 0.1]),  # closest to target - gets 'cold' (least bad)
            "word4": _make_unit([-1, 0, 0]),       # opposite of target
            "word5": _make_unit([0, -0.9, 0.1]),   # opposite of target
        })
        records = {
            "word1": GuessRecord(score=-5.0, provided_rank_external=20, score_rank_external=20, status="far"),
            "word2": GuessRecord(score=-3.0, provided_rank_external=30, score_rank_external=30, status="far"),
            "word3": GuessRecord(score=5.0, provided_rank_external=80, score_rank_external=80, status="cold"),
            "word4": GuessRecord(score=-15.0, provided_rank_external=5, score_rank_external=5, status="far"),
            "word5": GuessRecord(score=-12.0, provided_rank_external=8, score_rank_external=8, status="far"),
        }
        vec, conf, _ = build_online_target_vector(records, model, anchors, 999)
        assert vec is not None
        sim_to_target = float(vec @ target_dir)
        sim_to_opposite = float(vec @ _make_unit([-1, 0, 0]))
        # The learner should at least not point in the wrong direction
        assert sim_to_target > sim_to_opposite, (
            f"Learner pointed wrong way: sim_to_target={sim_to_target:.3f}, "
            f"sim_to_opposite={sim_to_opposite:.3f}"
        )

    def test_empty_records(self, anchors):
        model = FakeModel({"dummy": _make_unit([1, 0, 0])})
        vec, conf, _ = build_online_target_vector({}, model, anchors, 999)
        assert vec is None
        assert conf == 0.0

    def test_single_record(self, anchors):
        model = FakeModel({"word": _make_unit([1, 0, 0])})
        records = {"word": GuessRecord(score=50.0, provided_rank_external=900, score_rank_external=890)}
        vec, conf, _ = build_online_target_vector(records, model, anchors, 999)
        assert vec is not None

    def test_returns_learner(self, anchors):
        """build_online_target_vector should return the learner for uncertainty queries."""
        model = FakeModel({"word": _make_unit([1, 0, 0])})
        records = {"word": GuessRecord(score=50.0, provided_rank_external=900, score_rank_external=890)}
        _, _, learner = build_online_target_vector(records, model, anchors, 999)
        assert learner.update_count > 0
        # Should be able to compute uncertainties
        X = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        uncerts = learner.candidate_uncertainties(X)
        assert uncerts.shape == (2,)
        assert np.all(uncerts >= 0)
