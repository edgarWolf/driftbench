"""The metrics module."""

from abc import (
    ABCMeta,
    abstractmethod,
)
import numpy as np
from sklearn import metrics
from driftbench.drift_detection.helpers import (
    ThresholdSweep,
    find_drift_segments,
)


class Metric(metaclass=ABCMeta):
    @abstractmethod
    def __call__(self, prediction, targets):
        pass

    @property
    def name(self):
        return self.__class__.__name__

class RewardScore(Metric):
    pass


class JaccardScore(Metric):
    def __init__(self, reward_score=None):
        if reward_score is not None and not isinstance(reward_score, RewardScore):
            raise ValueError("The reward score has to be an instance of the RewardScore-class.")
        self.reward_score = reward_score

    def __call__(self, prediction, targets):
        score = metrics.jaccard_score(targets, prediction)
        if self.reward_score:
            score = np.mean([score, self.reward_score(prediction, targets)])
        return score


class JaccardOverThresholdScore(Metric):
    def __init__(self, thresholds, score_agg_func, reward_score=None):
        self.thresholds = thresholds
        self.score_agg_func = score_agg_func
        self.reward_score = reward_score

    def __call__(self, prediction, targets):
        jaccard_score = JaccardScore(reward_score=self.reward_score)
        jaccards = [jaccard_score((prediction > threshold).astype(int), targets)
                    for threshold in self.thresholds]
        return self.score_agg_func(jaccards)


class DistanceScore(RewardScore):
    def __call__(self, prediction, targets):
        target_indices = np.where(targets == 1)[0]
        pred_indices = np.where(prediction == 1)[0]
        pred_intersect = np.intersect1d(target_indices, pred_indices)
        target_diff = np.diff(target_indices)
        prediction_diff = np.diff(pred_intersect)
        prediction_distance_score = np.where(prediction_diff == 1)[0].shape[0]
        target_distance_score = np.where(target_diff == 1)[0].shape[0]
        return prediction_distance_score / target_distance_score


class ContinousSegmentRewardScore(RewardScore):
    def __init__(self, alpha=2):
        self.alpha = alpha

    def __call__(self, prediction, targets):
        gt_segments = find_drift_segments(targets)
        max_reward = np.sum(
            [self.alpha * (end - start + 1) - (self.alpha - 1) if (end - start > 0) else 0 for start, end in
             gt_segments])
        correct_predictions = np.logical_and(prediction, targets).astype(int)
        correct_pred_segments = find_drift_segments(correct_predictions)
        pred_reward = np.sum(
            [self.alpha * (end - start + 1) - (self.alpha - 1) if (end - start > 0) else 0 for start, end in
             correct_pred_segments])
        return pred_reward / max_reward


class BaseOverlapScore(Metric):
    """
    Base class for scores which measure how well a prediction overlaps the drift segments.

    Subclasses define how a single drift segment is scored. This is done for all thresholds
    of a `ThresholdSweep` at once, a binary prediction is the special case of one threshold.
    """

    def __call__(self, prediction, targets):
        """Scores a binary prediction."""
        return self.score_thresholds(ThresholdSweep(prediction, thresholds=[1]), targets)[0]

    def score_thresholds(self, sweep, targets):
        """Scores the prediction at every threshold of the sweep, averaged over the drift segments."""
        segments = find_drift_segments(targets)
        if not segments:
            return np.full(sweep.levels.size, np.nan)
        totals, weights = zip(*(self._score_segment(sweep, start, end) for start, end in segments))
        return sum(totals) / np.maximum(sum(weights), 1)

    @abstractmethod
    def _score_segment(self, sweep, start, end):
        """Returns the summed scores of a drift segment and the number of scores, for each threshold."""

    def _measure_overlap(self, sweep, start, end):
        """Returns the positives inside the segment, and how far they extend to its left and right."""
        ranks = sweep.ranks
        hits = sweep.count_positives(ranks[start:end + 1])
        left = np.maximum(sweep.leading_positives(ranks[start::-1]) - 1, 0)
        right = np.maximum(sweep.leading_positives(ranks[end:]) - 1, 0)
        return hits, left, right

    def _is_reversed(self, sweep):
        """
        Returns the thresholds with a drift at both ends of the prediction, but not in between.

        There, `find_drift_segments` pairs each start with the end of the preceding segment.
        """
        first, last = sweep.ranks[0], sweep.ranks[-1]
        return (sweep.ranks.min() < sweep.levels) & (sweep.levels <= min(first, last))


class OverlapScore(BaseOverlapScore):
    """The overlap of each drift segment with the predicted segments, relative to their joint length."""

    def _score_segment(self, sweep, start, end):
        if start > end:
            return np.zeros(sweep.levels.size), 0
        hits, left, right = self._measure_overlap(sweep, start, end)
        # Two adjacent positives belong to the same predicted segment.
        inside = sweep.ranks[start:end + 1]
        n_segments = hits - sweep.count_positives(np.minimum(inside[:-1], inside[1:]))
        # Every predicted segment is scored relative to the span of the first one. Hence, the
        # extension to the right only counts if there is no other predicted segment.
        span = end - start + 1 + left + np.where(n_segments == 1, right, 0)
        return np.where(self._is_reversed(sweep), 0, hits / span), np.maximum(n_segments, 1)


class SoftOverlapScore(BaseOverlapScore):
    """The share of drift in the span of a drift segment and all predicted segments overlapping it."""

    def _score_segment(self, sweep, start, end):
        if start > end:
            score, reversed_score = self._score_reversed_segment(sweep, end, start), 0
        else:
            length = end - start + 1
            hits, left, right = self._measure_overlap(sweep, start, end)
            score = (hits + left + right) / (length + left + right)
            # A reversed predicted segment contributes the negative length of the gap it spans.
            gaps = (length - hits + sweep.leading_negatives(sweep.ranks[:start][::-1])
                    + sweep.leading_negatives(sweep.ranks[end + 1:]))
            reversed_score = np.where(hits > 0, -gaps / length, 0)
        return np.where(self._is_reversed(sweep), reversed_score, score), 1

    def _score_reversed_segment(self, sweep, first_end, last_start):
        """Scores the segment given by drifts at both ends of the targets, see `_is_reversed`."""
        ranks = sweep.ranks
        between = ranks[first_end:last_start + 1]
        # Only predicted segments containing one of the two bounds overlap.
        left = sweep.leading_positives(ranks[first_end::-1])
        right = sweep.leading_positives(ranks[last_start:])
        covered = sweep.leading_positives(between) + sweep.leading_positives(between[::-1])
        span = left + right + last_start - first_end - 1
        is_split = (left > 0) & (right > 0) & (sweep.levels > between.min())
        return np.where(is_split, (left + right + covered - 2) / span, (left > 0) | (right > 0))


class TemporalAUC(Metric):
    """The temporal area under the curve."""
    _supported_integration_rules = ["step", "trapez"]

    def __init__(self, rule="step", soft=False):
        """
        Args:
            rule (str): The integration rule, either `step` or `trapez`.
            soft (bool): Whether to use the `SoftOverlapScore` instead of the `OverlapScore`.
        """
        if not self._is_valid_rule(rule):
            raise ValueError(
                f"Unknown rule {rule}: Supported integration rules are {TemporalAUC._supported_integration_rules}.")
        self.rule = rule
        self.soft = soft

    def _is_valid_rule(self, rule):
        return rule in TemporalAUC._supported_integration_rules

    def __call__(self, prediction, targets, return_scores=False):
        sweep = ThresholdSweep(prediction)
        negatives = sweep.ranks[targets == 0]
        fpr = sweep.count_positives(negatives) / negatives.size
        overlap_score = SoftOverlapScore() if self.soft else OverlapScore()
        overlap = overlap_score.score_thresholds(sweep, targets)

        if return_scores:
            return sweep.thresholds, fpr, overlap

        if self.rule == "trapez":
            return metrics.auc(fpr, overlap)
        elif self.rule == "step":
            return np.sum(np.diff(fpr[::-1]) * overlap[::-1][:-1])

    @property
    def name(self):
        return f"{'SoftTAUC' if self.soft else 'TAUC'}-{self.rule}"


class SoftTAUC(TemporalAUC):
    """A softened version of the TAUC, equivalent to `TemporalAUC` with `soft=True`."""

    def __init__(self, rule="step"):
        super().__init__(rule=rule, soft=True)

    @property
    def name(self):
        return "SoftTAUC"


class AUC(Metric):
    """The area under the curve."""

    def __call__(self, prediction, target):
        prediction = np.nan_to_num(prediction, 0)
        return metrics.roc_auc_score(target, prediction)
