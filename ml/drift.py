"""Drift between live inputs and the training profile, shared by the app and the pipeline."""

DRIFT_THRESHOLD = 0.20


def compare_distributions(live_values, reference_shares):
    """Total variation distance between category shares: 0 = identical, 1 = no overlap."""
    live = live_values.astype(str).value_counts(normalize=True).to_dict()
    categories = set(live) | set(reference_shares)
    return 0.5 * sum(abs(live.get(c, 0.0) - reference_shares.get(c, 0.0)) for c in categories)
