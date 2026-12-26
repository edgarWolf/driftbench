import numpy as np
import unittest

from driftbench.drift_detection.helpers import (
    find_drift_segments,
    find_evaluation_segments,
    has_overlap,
)
from driftbench.drift_detection.metrics import (
    AUC,
    JaccardScore,
    JaccardOverThresholdScore,
    DistanceScore,
    ContinousSegmentRewardScore,
    OverlapScore,
    SoftOverlapScore,
    SoftTAUC,
    TemporalAUC,
)


class TestJaccardIndex(unittest.TestCase):
    def test_jaccard_index_equals_0(self):
        prediction = [0, 0, 0, 0]
        targets = [1, 1, 1, 1]
        expected = 0.0
        jaccard_index = JaccardScore()
        actual = jaccard_index(prediction, targets)
        self.assertAlmostEqual(expected, actual)

    def test_jaccard_index_equals_1(self):
        prediction = [0, 1, 0, 1]
        targets = [0, 1, 0, 1]
        expected = 1.0
        jaccard_index = JaccardScore()
        actual = jaccard_index(prediction, targets)
        self.assertAlmostEqual(expected, actual)

    def test_jaccard_index_equals_0_5(self):
        prediction = [0, 1, 1, 0, 0, 0, 0]
        targets = [0, 1, 1, 0, 1, 1, 0]
        expected = 0.5
        jaccard_index = JaccardScore()
        actual = jaccard_index(prediction, targets)
        self.assertAlmostEqual(expected, actual)

    def test_additional_score_yields_other_score(self):
        targets = np.array([0, 1, 1, 1, 0])
        prediction = np.array([0, 1, 1, 0, 0])
        jaccard_index1 = JaccardScore(reward_score=DistanceScore())
        jaccard_index2 = JaccardScore()
        better_score = jaccard_index1(prediction, targets)
        worse_score = jaccard_index2(prediction, targets)
        self.assertTrue(better_score, worse_score)


class TestJaccardOverThreshold(unittest.TestCase):
    def test_no_score_above_threshold_with_wrong_prediction(self):
        scores = np.array([0, 0, 0, 0])
        targets = np.array([0, 1, 1, 0])
        thresholds = np.array([1.0])
        agg_func = np.mean
        expected = 0.0
        jaccard_over_threshold = JaccardOverThresholdScore(thresholds, agg_func)
        actual = jaccard_over_threshold(scores, targets)
        self.assertEqual(expected, actual)

    def test_score_above_threshold_with_correct_prediction(self):
        scores = np.array([0, 1, 1, 0])
        targets = np.array([0, 1, 1, 0])
        thresholds = np.array([0.5])
        agg_func = np.mean
        expected = 1.0
        jaccard_over_threshold = JaccardOverThresholdScore(thresholds, agg_func)
        actual = jaccard_over_threshold(scores, targets)
        self.assertEqual(expected, actual)

    def test_score_above_threshold_with_partial_correct_prediction(self):
        scores = np.array([0, 0, 1, 1])
        targets = np.array([0, 1, 1, 0])
        thresholds = np.array([0.5])
        agg_func = np.mean
        expected = 1 / 3
        jaccard_over_threshold = JaccardOverThresholdScore(thresholds, agg_func)
        actual = jaccard_over_threshold(scores, targets)
        self.assertEqual(expected, actual)


class TestDistanceScore(unittest.TestCase):
    def test_perfect_score(self):
        targets = np.array([0, 1, 1, 1, 0])
        scores = np.array([0, 1, 1, 1, 0])
        expected = 1.0
        distance_score = DistanceScore()
        actual = distance_score(scores, targets)
        self.assertEqual(expected, actual)

    def test_wrong_prediction_score(self):
        targets = np.array([0, 1, 1, 1, 0])
        scores = np.array([1, 0, 0, 0, 1])
        expected = 0.0
        distance_score = DistanceScore()
        actual = distance_score(scores, targets)
        self.assertEqual(expected, actual)

    def test_no_continous_prediction_score_equals_zero(self):
        targets = np.array([0, 1, 1, 1, 0])
        scores = np.array([0, 1, 0, 1, 0])
        expected = 0.0
        distance_score = DistanceScore()
        actual = distance_score(scores, targets)
        self.assertEqual(expected, actual)

    def test_equal_number_of_ones_different_score(self):
        targets = np.array([0, 1, 1, 1, 0])
        scores1 = np.array([0, 1, 1, 0, 0])
        scores2 = np.array([0, 1, 0, 1, 0])
        distance_score = DistanceScore()
        better_score = distance_score(scores1, targets)
        worse_score = distance_score(scores2, targets)
        self.assertTrue(better_score > worse_score)

    def test_multiple_segments(self):
        targets = np.array([0, 1, 1, 1, 0, 0, 1, 1, 1, 0])
        scores1 = np.array([0, 1, 1, 0, 0, 0, 0, 1, 1, 0])
        scores2 = np.array([0, 1, 0, 1, 0, 0, 0, 1, 1, 0])
        distance_score = DistanceScore()
        better_score = distance_score(scores1, targets)
        worse_score = distance_score(scores2, targets)
        self.assertTrue(better_score > worse_score)


class TestContinousSegmentsRewardScore(unittest.TestCase):
    def test_perfect_score(self):
        targets = np.array([0, 1, 1, 1, 0])
        scores = np.array([0, 1, 1, 1, 0])
        expected = 1.0
        continuous_segments_reward_score = ContinousSegmentRewardScore()
        actual = continuous_segments_reward_score(scores, targets)
        self.assertEqual(expected, actual)

    def test_wrong_prediction_score(self):
        targets = np.array([0, 1, 1, 1, 0])
        scores = np.array([1, 0, 0, 0, 1])
        expected = 0.0
        continuous_segments_reward_score = ContinousSegmentRewardScore()
        actual = continuous_segments_reward_score(scores, targets)
        self.assertEqual(expected, actual)

    def test_no_continous_prediction_score_equals_zero(self):
        targets = np.array([0, 1, 1, 1, 0])
        scores = np.array([0, 1, 0, 1, 0])
        expected = 0.0
        continuous_segments_reward_score = ContinousSegmentRewardScore()
        actual = continuous_segments_reward_score(scores, targets)
        self.assertEqual(expected, actual)

    def test_equal_number_of_ones_different_score(self):
        targets = np.array([0, 1, 1, 1, 0])
        scores1 = np.array([0, 1, 1, 0, 0])
        scores2 = np.array([0, 1, 0, 1, 0])
        continuous_segments_reward_score = ContinousSegmentRewardScore()
        better_score = continuous_segments_reward_score(scores1, targets)
        worse_score = continuous_segments_reward_score(scores2, targets)
        self.assertTrue(better_score > worse_score)

    def test_lower_alpha_equals_higher_score_with_same_non_perfect_prediction(self):
        """
        This test ensures, that a lower alpha value returns a higher reward score
        than a higher alpha value. This is due to the maximum reward being a
        multiple of alpha, and a non-perfect prediction will always miss such a multiple
        of alpha. The higher the alpha, the higher multiple will be missing, and thus
        returning a lower score.
        """
        targets = np.array([0, 1, 1, 1, 0])
        scores = np.array([0, 1, 1, 0, 0])
        higher_continuous_segments_reward_score = ContinousSegmentRewardScore(alpha=1)
        lower_continuous_segments_reward_score = ContinousSegmentRewardScore(alpha=2)
        higher_score = higher_continuous_segments_reward_score(scores, targets)
        lower_score = lower_continuous_segments_reward_score(scores, targets)
        self.assertTrue(higher_score > lower_score)

    def test_multiple_segments(self):
        targets = np.array([0, 1, 1, 1, 0, 0, 1, 1, 1, 0])
        scores1 = np.array([0, 1, 1, 0, 0, 0, 0, 1, 1, 0])
        scores2 = np.array([0, 1, 0, 1, 0, 0, 0, 1, 1, 0])
        continuous_segments_reward_score = ContinousSegmentRewardScore()
        better_score = continuous_segments_reward_score(scores1, targets)
        worse_score = continuous_segments_reward_score(scores2, targets)
        self.assertTrue(better_score > worse_score)


class TestOverlapScore(unittest.TestCase):
    def test_prediction_always_drift(self):
        prediction = np.ones(10)
        targets = np.zeros(10)
        targets[3:6] = 1
        expected = 3 / 10
        actual = OverlapScore()(prediction, targets)
        self.assertEqual(expected, actual)

    def test_prediction_no_drift(self):
        prediction = np.zeros(10)
        targets = np.zeros(10)
        targets[3:6] = 1
        expected = 0.0
        actual = OverlapScore()(prediction, targets)
        self.assertEqual(expected, actual)

    def test_perfect_prediction(self):
        targets = np.zeros(10)
        targets[3:6] = 1
        prediction = targets[:]
        expected = 1.0
        actual = OverlapScore()(prediction, targets)
        self.assertEqual(expected, actual)

    def test_prediction_overlaps_targets(self):
        prediction = np.zeros(10)
        prediction[3:8] = 1
        targets = np.zeros(10)
        targets[4:7] = 1
        expected = 3 / 5
        actual = OverlapScore()(prediction, targets)
        self.assertEqual(expected, actual)

    def test_prediction_contained_in_targets(self):
        prediction = np.zeros(10)
        prediction[4:7] = 1
        targets = np.zeros(10)
        targets[3:8] = 1
        expected = 3 / 5
        actual = OverlapScore()(prediction, targets)
        self.assertEqual(expected, actual)

    def test_multiple_drifts_in_targets(self):
        prediction = np.zeros(20)
        prediction[4:7] = 1
        prediction[10:16] = 1
        targets = np.zeros(20)
        targets[3:8] = 1
        targets[12:18] = 1
        expected = ((3 / 5) + (1 / 2)) / 2
        actual = OverlapScore()(prediction, targets)
        self.assertEqual(expected, actual)

class TestTemporalAUC(unittest.TestCase):

    def test_invalid_rule(self):
        rule = "lagrange"
        self.assertRaises(ValueError, TemporalAUC, rule)

    def test_prediction_only_drifts(self):
        prediction = np.ones(10)
        targets = np.zeros(10)
        targets[3:6] = 1
        score = TemporalAUC(rule="trapez")(prediction, targets)
        actual = 0 < score < 1 /3
        expected = True
        self.assertEqual(expected, actual)
        expected = TemporalAUC(rule="step")(prediction, targets)
        actual = 0
        self.assertEqual(expected, actual)

    def test_prediction_no_drifts(self):
        prediction = np.zeros(10)
        targets = np.zeros(10)
        targets[3:6] = 1
        expected = (3 / 10) / 2
        actual = TemporalAUC(rule="trapez")(prediction, targets)
        self.assertEqual(expected, actual)
        expected = TemporalAUC(rule="step")(prediction, targets)
        actual = 0
        self.assertEqual(expected, actual)

    def test_ordinary_prediction(self):
        prediction = [0.2, 0.4, 0.7, 0.7, 0.7, 0.6, 0.6, 0.5, 0.3, 0.1]
        targets = np.zeros(10)
        targets[3:6] = 1
        score = TemporalAUC(rule="trapez")(prediction, targets)
        expected = True
        actual = 0 < score < 1
        self.assertEqual(expected, actual)
        score = TemporalAUC(rule="step")(prediction, targets)
        expected = True
        actual = 0 < score < 1
        self.assertEqual(expected, actual)

    def test_perfect_prediction(self):
        targets = np.zeros(10)
        targets[3:6] = 1
        prediction = targets[:]
        score1 = TemporalAUC(rule="trapez")(prediction, targets)
        expected = 0 < score1 < 1
        actual = True
        self.assertEqual(expected, actual)
        score2 = TemporalAUC(rule="step")(prediction, targets)
        self.assertTrue(score2 > score1)
        self.assertTrue(0 <= score2 <= 1)


def reference_overlap(prediction, targets):
    """Direct definition of the OverlapScore for one binary prediction."""
    pred_segments = find_drift_segments(prediction)
    scores = []
    for start, end in find_drift_segments(targets):
        segment = find_evaluation_segments([(start, end)], pred_segments)
        if not segment:
            scores.append(0.0)
            continue
        seg_start, seg_end = segment[0]
        for pred_start, pred_end in pred_segments:
            if has_overlap((seg_start, seg_end), (pred_start, pred_end)):
                overlap = max(0, min(end, pred_end) - max(start, pred_start) + 1)
                scores.append(overlap / (seg_end - seg_start + 1))
    return np.mean(scores)


def reference_soft_overlap(prediction, targets):
    """Direct definition of the SoftOverlapScore for one binary prediction."""
    scores = []
    for segment in find_drift_segments(targets):
        overlapping = [s for s in find_drift_segments(prediction) if has_overlap(s, segment)]
        span_start = min([start for start, _ in overlapping] + [segment[0]])
        span_end = max([end for _, end in overlapping] + [segment[1]])
        scores.append(sum(end - start + 1 for start, end in overlapping) / (span_end - span_start + 1))
    return np.mean(scores)


class TestSoftParameter(unittest.TestCase):
    def test_soft_tauc_equals_temporal_auc_with_soft(self):
        prediction = np.array([0.1, 0.8, 0.3, 0.9, 0.4, 0.2])
        targets = np.array([0, 1, 1, 1, 0, 0])
        for rule in ["step", "trapez"]:
            expected = TemporalAUC(rule, soft=True)(prediction, targets)
            self.assertEqual(expected, SoftTAUC(rule)(prediction, targets))
            self.assertNotEqual(expected, TemporalAUC(rule)(prediction, targets))

    def test_names(self):
        self.assertEqual("TAUC-step", TemporalAUC().name)
        self.assertEqual("SoftTAUC-trapez", TemporalAUC("trapez", soft=True).name)
        self.assertEqual("SoftTAUC", SoftTAUC().name)


class TestTemporalCurves(unittest.TestCase):
    def assert_matches_reference(self, prediction, targets):
        thresholds = np.sort(np.append(np.unique(prediction), np.inf))
        binary = [(prediction >= threshold).astype(int) for threshold in thresholds]
        fpr = np.array([row[targets == 0].mean() for row in binary])
        for metric, overlap_score, reference in [
            (TemporalAUC, OverlapScore(), reference_overlap),
            (SoftTAUC, SoftOverlapScore(), reference_soft_overlap),
        ]:
            with self.subTest(metric=metric.__name__, prediction=prediction, targets=targets):
                expected = np.array([reference(row, targets) for row in binary])
                single = [overlap_score(row, targets) for row in binary]
                np.testing.assert_allclose(single, expected, rtol=1e-14)
                actual_thresholds, actual_fpr, actual = metric()(prediction, targets, return_scores=True)
                np.testing.assert_array_equal(actual_thresholds, thresholds)
                np.testing.assert_array_equal(actual_fpr, fpr)
                np.testing.assert_allclose(actual, expected, rtol=1e-14)
                step = np.sum(-np.diff(fpr) * expected[1:])
                trapez = np.trapz(expected[::-1], fpr[::-1])
                self.assertAlmostEqual(metric("step")(prediction, targets), step)
                self.assertAlmostEqual(metric("trapez")(prediction, targets), trapez)

    def test_fragmented_and_shared_runs(self):
        self.assert_matches_reference(
            np.array([0, 3, 3, 1, 2, 1, 3, 3, 3, 3, 1, 0]),
            np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0]),
        )

    def test_positive_at_both_ends(self):
        prediction = np.array([3, 1, 2, 0, 0, 3, 2, 3])
        self.assert_matches_reference(prediction, np.array([0, 1, 1, 1, 0, 1, 0, 0]))
        self.assert_matches_reference(prediction, np.array([1, 1, 0, 0, 1, 0, 0, 1]))

    def test_positive_at_both_ends_does_not_affect_detected_drift(self):
        prediction = np.array([1, 0, 1, 1, 1, 0, 1])
        targets = np.array([0, 0, 1, 1, 1, 0, 0])
        for overlap_score in [OverlapScore(), SoftOverlapScore()]:
            self.assertEqual(1.0, overlap_score(prediction, targets))
            self.assertEqual(1.0, overlap_score(prediction, prediction))

    def test_nonfinite_thresholds(self):
        self.assert_matches_reference(
            np.array([np.nan, 1, np.inf, -np.inf, 1]),
            np.array([0, 1, 0, 1, 0]),
        )

    def test_random_curves(self):
        rng = np.random.default_rng(42)
        for _ in range(25):
            self.assert_matches_reference(rng.integers(0, 8, 24), rng.integers(0, 2, 24))


class TestAUC(unittest.TestCase):
    def test_nan_is_treated_as_zero(self):
        prediction = np.array([np.nan, 0.2, 0.9, -0.4])
        targets = np.array([0, 0, 1, 1])
        expected = AUC()(np.array([0, 0.2, 0.9, -0.4]), targets)
        self.assertEqual(expected, AUC()(prediction, targets))

    def test_prediction_is_not_modified(self):
        prediction = np.array([np.nan, 0.2, 0.9, 0.4])
        original = prediction.copy()
        # Some detectors return read-only arrays, depending on the pandas version.
        prediction.flags.writeable = False
        self.assertEqual(1.0, AUC()(prediction, np.array([0, 0, 1, 1])))
        np.testing.assert_array_equal(original, prediction)
