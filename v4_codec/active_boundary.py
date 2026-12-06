"""Semi-Markov partition search and reference span marginals."""

import numpy as np
import torch
from torch.nn import functional as F


def best_partition(scores, *, max_tokens=None):
    """Highest-scoring complete path; column k scores a span of k+1 frames."""
    if max_tokens is not None:
        return upper_budget_path(scores, max_tokens)
    return _best_path(scores.detach().float().cpu().numpy())


def _best_path(values, *, prefer_fewer=False):
    size = len(values)
    best = np.zeros(size + 1, dtype=np.float64)
    widths = np.zeros(size + 1, dtype=np.int32)
    word_counts = np.zeros(size + 1, dtype=np.int32) if prefer_fewer else None
    for end in range(1, size + 1):
        candidates = np.arange(1, min(4, end) + 1)
        options = best[end - candidates] + values[end - candidates, candidates - 1]
        winner = int(options.argmax())
        if word_counts is not None:
            ties = np.flatnonzero(options == options[winner])
            winner = ties[word_counts[end - candidates[ties]].argmin()]
            word_counts[end] = 1 + word_counts[end - candidates[winner]]
        widths[end], best[end] = candidates[winner], options[winner]
    path = []
    while size:
        width = int(widths[size])
        path.append((size - width, width))
        size -= width
    return list(reversed(path))


def _count_scores(values, count, *, reverse=False, trace=False, complete_scores=None):
    """Best score at each position after exactly count spans from one end."""
    size = len(values)
    previous = np.full(size + 1, -np.inf)
    previous[size if reverse else 0] = 0.0
    choices = np.zeros((count + 1, size + 1), dtype=np.int8) if trace else None
    for step in range(1, count + 1):
        current = np.full_like(previous, -np.inf)
        for width in range(1, min(4, size) + 1):
            dest = slice(None, -width) if reverse else slice(width, None)
            src = slice(width, None) if reverse else slice(None, -width)
            candidate = previous[src] + values[: size + 1 - width, width - 1]
            if trace:
                better = candidate > current[dest]
                choices[step, dest][better] = width
            np.maximum(current[dest], candidate, out=current[dest])
        previous = current
        if complete_scores is not None:
            complete_scores[step] = current[-1]
    return previous, choices


def upper_budget_path(scores, max_tokens):
    """Highest scoring complete path up to the budget. Ties use fewer words."""
    values = scores.detach().cpu().double().numpy()
    size = len(values)
    if not size or not (size + 3) // 4 <= max_tokens <= size:
        raise ValueError("infeasible token budget")
    best = _best_path(values, prefer_fewer=True)
    if len(best) <= max_tokens:
        return best
    complete = np.full(max_tokens + 1, -np.inf)
    _count_scores(values, max_tokens, complete_scores=complete)
    return fixed_count_path(scores, int(complete.argmax()))


def fixed_count_path(scores, tokens):
    """Highest-scoring full partition of exactly K tokens, with bounded traceback storage."""
    values = scores.detach().cpu().double().numpy()
    size = len(values)
    if not size or not (size + 3) // 4 <= tokens <= size:
        raise ValueError("infeasible token count")

    def solve(start, end, count):
        size = end - start
        if size == count or size == 4 * count:
            width = size // count
            return [(i, width) for i in range(start, end, width)]
        local = values[start:end]
        if (count + 1) * (size + 1) <= 1_000_000:
            _, choices = _count_scores(local, count, trace=True)
            spans = []
            for step in range(count, 0, -1):
                width = int(choices[step, size])
                size -= width
                spans.append((start + size, width))
            return spans[::-1]
        # Recover an optimal midpoint without keeping a quadratic backpointer
        # table for long recordings.
        left = count // 2
        head, _ = _count_scores(local, left)
        tail, _ = _count_scores(local, count - left, reverse=True)
        split = start + int(np.argmax(head + tail))
        return solve(start, split, left) + solve(split, end, count - left)

    return solve(0, size, tokens)


def span_marginals(scores, temperature=0.5):
    """Forward-backward edge probabilities over all valid partitions of one utterance."""
    scores = scores / temperature
    length = len(scores)
    zero = scores.new_zeros(())
    alpha = [zero]
    for end in range(1, length + 1):
        paths = [alpha[end - w] + scores[end - w, w - 1] for w in range(1, min(4, end) + 1)]
        alpha.append(torch.stack(paths).logsumexp(0))
    beta = [None] * length + [zero]
    for start in reversed(range(length)):
        paths = [scores[start, w - 1] + beta[start + w] for w in range(1, min(4, length - start) + 1)]
        beta[start] = torch.stack(paths).logsumexp(0)
    prefix, suffix = torch.stack(alpha), torch.stack(beta)
    columns = []
    for width in range(1, 5):
        count = max(0, length - width + 1)
        prob = (prefix[:count] + scores[:count, width - 1] + suffix[width:] - prefix[-1]).exp()
        columns.append(F.pad(prob, (0, length - count)))
    return torch.stack(columns, dim=1)
