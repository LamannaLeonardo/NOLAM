"""
Estimate the observation noise of plan traces, i.e. the probability that an observed literal is flipped.

An action can only change the atoms whose objects are all among its arguments (or are domain constants). Between two
consecutive actions that can change it, the true value of an atom is therefore constant, and the observations that
disagree with it are noise. The noise is estimated by maximum likelihood over these segments, where the true value of
each segment is hidden.
"""
from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np

from nolam.algorithm.Observation import Observation
from nolam.algorithm.Trace import Trace

__all__ = ["estimate_noise"]

# EM stops when the noise changes by less than the tolerance. EM takes tiny steps when the noise is close to 0.5, hence
# a larger tolerance would stop it far from the maximum
EM_TOLERANCE = 1e-7
EM_MAX_ITERATIONS = 100_000

# Estimates above this value are unreliable: observations are almost random, and carry little information on the noise
MAX_RELIABLE_NOISE = 0.45

# Keep probabilities away from 0 and 1, where EM would get stuck
MIN_PROBABILITY = 1e-9

# The noise EM starts from must be lower than 0.5, where every observation is uninformative and EM would not move
MIN_INITIAL_NOISE = 1e-6
MAX_INITIAL_NOISE = 0.499


class _Segment:
    """
    Observations of an atom among which its true value is constant.
    """
    __slots__ = ("n_true", "n_false", "last_value")

    def __init__(self) -> None:
        self.n_true = 0
        self.n_false = 0
        self.last_value: bool | None = None


def estimate_noise(traces: Sequence[Trace], constants: Iterable[str] = ()) -> float:
    """
    Estimate the probability that an observed literal is flipped, assuming that literals are flipped independently
    with the same probability, which is lower than 0.5 (a noise e and a noise 1 - e are indistinguishable).

    :param traces: traces whose states specify both positive and negative literals
    :type traces: Sequence[Trace]
    :param constants: domain constants, which an action can affect without having them as arguments
    :type constants: Iterable[str]
    :returns: the maximum likelihood estimate of the noise, between 0 and 0.5
    :rtype: float
    :raises ValueError: if no atom is observed at least twice while its true value cannot change
    """
    segments: Counter[tuple[str, int, int]] = Counter()
    n_pairs = n_disagreements = n_missing = 0
    constants = frozenset(constants)

    for trace in traces:
        trace_segments, trace_pairs, trace_disagreements, trace_missing = _collect_segments(trace, constants)
        segments.update(trace_segments)
        n_pairs += trace_pairs
        n_disagreements += trace_disagreements
        n_missing += trace_missing

    if n_pairs == 0:
        raise ValueError("Cannot estimate the observation noise: no atom is observed at least twice while its true "
                         "value cannot change. Please provide the noise e.")

    if n_missing > 0:
        logging.warning(f"{n_missing} literals are missing in the trace states. The estimated noise is wrong if "
                        f"whether a literal is missing depends on its value, e.g. if only negative literals are "
                        f"missing.")

    noise = _run_em(segments, _pairwise_noise(n_disagreements / n_pairs))

    if noise > MAX_RELIABLE_NOISE:
        logging.warning(f"The estimated noise {noise:.3f} is close to 0.5, where the traces carry little information "
                        f"on the noise. The estimate may be unreliable.")

    return noise


def _collect_segments(trace: Trace,
                      constants: frozenset[str]) -> tuple[Counter[tuple[str, int, int]], int, int, int]:
    """
    Split the observations of every atom at the actions that can change it.

    :param trace: the trace to split
    :type trace: Trace
    :param constants: domain constants
    :type constants: frozenset[str]
    :returns: how many segments have a given (predicate, number of true observations, number of false observations),
        the number of pairs of consecutive observations in the same segment, how many of these pairs disagree, and the
        number of literals missing in the trace states
    :rtype: tuple[Counter[tuple[str, int, int]], int, int, int]
    """
    closed: Counter[tuple[str, int, int]] = Counter()
    segments: dict[str, _Segment] = {}
    signatures: dict[str, tuple[str, frozenset[str]]] = {}
    n_pairs = n_disagreements = n_observed = 0

    for i, observation in enumerate(trace.observations):

        for atom, value in _iter_literals(observation):
            if atom not in signatures:
                signatures[atom] = _split_atom(atom)
            segment = segments.setdefault(atom, _Segment())
            if segment.last_value is not None:
                n_pairs += 1
                n_disagreements += segment.last_value != value
            segment.last_value = value
            segment.n_true += value
            segment.n_false += not value
            n_observed += 1

        if i < len(trace.actions):
            action = trace.actions[i]
            if action is None:  # an unknown action can change every atom
                changeable = list(segments)
            else:
                action_objects = constants.union(action.parameters)
                changeable = [atom for atom in segments if signatures[atom][1] <= action_objects]
            for atom in changeable:
                segment = segments.pop(atom)
                closed[signatures[atom][0], segment.n_true, segment.n_false] += 1

    for atom, segment in segments.items():
        closed[signatures[atom][0], segment.n_true, segment.n_false] += 1

    n_missing = len(signatures) * len(trace.observations) - n_observed

    return closed, n_pairs, n_disagreements, n_missing


def _iter_literals(observation: Observation) -> Iterable[tuple[str, bool]]:
    """
    Iterate over the observed atoms and their values.
    """
    for atoms in observation.positive_literals.values():
        for atom in atoms:
            yield atom, True
    for atoms in observation.negative_literals.values():
        for atom in atoms:
            yield atom[len("not_"):], False


def _split_atom(atom: str) -> tuple[str, frozenset[str]]:
    """
    Split an atom, e.g. on(a,b), into its predicate and the set of its objects.
    """
    predicate, objects = atom[:-1].split("(", 1)
    return predicate, frozenset(o for o in objects.split(",") if o)


def _pairwise_noise(disagreement_rate: float) -> float:
    """
    Compute the noise from how often two observations of the same value disagree, i.e. solve rate = 2e(1 - e).
    """
    return (1 - math.sqrt(max(0., 1 - 2 * disagreement_rate))) / 2


def _run_em(segments: Counter[tuple[str, int, int]], initial_noise: float) -> float:
    """
    Maximize the likelihood of the segments by expectation maximization. The parameters are the noise, and the
    probability that a segment is true for every predicate.

    :param segments: how many segments have a given (predicate, number of true observations, number of false
        observations)
    :type segments: Counter[tuple[str, int, int]]
    :param initial_noise: the noise to start from
    :type initial_noise: float
    :returns: the maximum likelihood estimate of the noise
    :rtype: float
    """
    # Sort segments, since the order of a set of strings changes among runs and so would rounding errors
    rows = sorted(segments.items())
    predicate_ids = {p: i for i, p in enumerate(sorted({p for (p, _, _), _ in rows}))}
    predicate = np.array([predicate_ids[p] for (p, _, _), _ in rows])
    n_true = np.array([n for (_, n, _), _ in rows], dtype=float)
    n_false = np.array([n for (_, _, n), _ in rows], dtype=float)
    weight = np.array([count for _, count in rows], dtype=float)

    n_segments = np.bincount(predicate, weight)
    n_observations = weight @ (n_true + n_false)

    noise = min(max(initial_noise, MIN_INITIAL_NOISE), MAX_INITIAL_NOISE)
    prob_true = np.full(len(predicate_ids), 0.5)

    for _ in range(EM_MAX_ITERATIONS):

        # E-step: probability that the true value of each segment is true, computed from its log odds
        log_odds = (np.log(prob_true) - np.log1p(-prob_true))[predicate] \
                   + (n_true - n_false) * (math.log1p(-noise) - math.log(noise))
        is_true = np.exp(-np.logaddexp(0, -log_odds))

        # M-step: average of the true segments of each predicate, and expected ratio of flipped observations
        prob_true = np.clip(np.bincount(predicate, weight * is_true) / n_segments,
                            MIN_PROBABILITY, 1 - MIN_PROBABILITY)
        n_flipped = weight @ (is_true * n_false + (1 - is_true) * n_true)
        previous_noise = noise
        noise = min(max(float(n_flipped / n_observations), MIN_PROBABILITY), 1 - MIN_PROBABILITY)

        if abs(noise - previous_noise) < EM_TOLERANCE:
            break
    else:
        logging.warning(f"The noise estimation did not converge in {EM_MAX_ITERATIONS} iterations.")

    # The likelihood does not change when both the noise and the true values are inverted
    return min(noise, 1 - noise)
