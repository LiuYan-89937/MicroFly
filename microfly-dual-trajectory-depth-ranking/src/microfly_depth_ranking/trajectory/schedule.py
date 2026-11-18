"""Fixed-time trajectory handoff condition."""


def time_handoff_due(reference, elapsed_s, fraction):
    """Trigger the next prediction once the configured portion of the horizon elapses."""
    return elapsed_s >= reference.duration * fraction
