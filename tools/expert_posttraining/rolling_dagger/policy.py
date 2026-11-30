"""Resolve the rollout policy and its frozen scoring head across DAgger iterations."""
from pathlib import Path


def resolve_policy(policy, root):
    """Give the collector, trainer and handoff receipts the same artifact paths."""
    resolved = dict(policy)
    for key in ('collection', 'checkpoint', 'scoring_checkpoint'):
        if key in resolved:
            resolved[key] = str((root / resolved[key]).resolve())
    return resolved


def load_policy(policy):
    import torch

    def checkpoint(path):
        return torch.load(path, map_location="cpu", weights_only=True)

    path = Path(policy["checkpoint"]).resolve(strict=True)
    saved = checkpoint(path)
    if saved["progress"]["epoch"] != policy["epoch"]:
        raise ValueError(f"Rollout checkpoint epoch differs from its manifest: {path}")
    scoring_path = Path(policy.get("scoring_checkpoint", path)).resolve(strict=True)
    scoring = saved if scoring_path == path else checkpoint(scoring_path)
    navigation = Path(scoring["identity"]["source_checkpoint"]).resolve(strict=True)
    if scoring["progress"]["epoch"] != policy.get("scoring_epoch", policy["epoch"]):
        raise ValueError("Unexpected frozen scoring checkpoint.")
    if scoring_path == path:
        original = checkpoint(navigation)
        if original["progress"]["epoch"] != policy["trajectory_epoch"]:
            raise ValueError("Unexpected initial trajectory checkpoint.")
        reference = original["model"]
        names = [name for name in reference if not name.startswith("risk_head.")]
    else:
        if (saved["identity"]["settings"]["training"]["stage"] != "trajectory" or
                Path(saved["identity"]["source_trajectory_checkpoint"]).resolve() != navigation):
            raise ValueError("The cycle policy belongs to a different trajectory-training lineage.")
        reference = scoring["model"]
        names = [name for name in reference if name.startswith("risk_head.")]
    if (not names or reference.keys() != saved["model"].keys() or
            any(not torch.equal(reference[name], saved["model"][name]) for name in names)):
        raise ValueError(f"Checkpoint does not reproduce its declared frozen weights: {path}")
    return saved, navigation, len(names)
