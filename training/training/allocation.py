"""Progressive R2 allocation for classifiers and LUT-aware stage selection for QNLI."""


def next_batch(order, rates, previous_changes, passed, step_size):
    """Extend C2 until a batch fails, then retry it as C1 and only extend C1.

    previous_changes identifies the actual last batch, which may be smaller
    than step_size. An empty result ends the search.
    """
    if step_size <= 0:
        raise ValueError("R2 step size must be positive")
    if passed:
        # A successful C1 batch permanently switches subsequent additions to C1.
        rate = 0.7 if any(0 < r < 1 for r in rates.values()) else 1.0
        new = [n for n in order if rates[n] == 0][:step_size]
        if not new:
            return {}, "all_projections_assigned"
        return dict.fromkeys(new, rate), "extend_c1" if rate < 1 else "extend_c2"

    # Retry exactly the failed batch, even for a partial batch at the end.
    # R1 has no changes record, so start with the most sensitive active tail.
    batch = list(previous_changes) or [n for n in order if rates[n] > 0][-step_size:]
    if not batch:
        return {}, "no_active_projections"
    if any(rates[n] != 1 for n in batch):
        return {}, "c1_failed"
    return dict.fromkeys(batch, 0.7), "retry_as_c1"


def best_stage(reports):
    """Prefer more PQ coverage and break ties by validation accuracy with quantized LUTs."""
    eligible = [
        name
        for name, r in reports.items()
        if r["held"]["within_budget"] and r["int8-lut"]["within_budget"]
    ]

    def score(name):
        r = reports[name]
        return (10 * r["full_pq"] + 7 * r["hybrid_pq"], r["int8-lut"]["correct"])

    return max(eligible, key=score, default=None)
