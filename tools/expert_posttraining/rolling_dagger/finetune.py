"""Fine-tune a trained navigator on one recorded DAgger round and original replay."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import time
import tomllib

from microfly.artifacts import file_identity, save_json
from tools.expert_posttraining.configuration import load
from .__main__ import ROOT, read, read_config


def collection_ready(dataset, design, *, interval, stopped, publish):
    """Wait for the collector's final commit, including its per-state quotas."""
    target = design["round_observations"]
    last = None
    while not stopped():
        receipt = read(dataset / "progress.json")
        status, accepted = receipt["status"], receipt["counts"]["accepted"]
        if status == "complete":
            if accepted != target or receipt["target"] != target:
                raise ValueError("Completed collection disagrees with the designed round size.")
            if "state_quota" in design:
                leaves = receipt["leaves"]
                if sum(r["target"] for r in leaves) != target or any(r["accepted"] != r["target"] for r in leaves):
                    raise ValueError("Completed collection still has unfilled state quotas.")
            return True
        if interval is None:
            raise ValueError("The DAgger source is not a completed round.")
        if (status, accepted) != last:
            publish("waiting_for_collection", collection_status=status, accepted=accepted, target=target)
            last = status, accepted
        time.sleep(interval)
    publish("stopped_by_request")
    return False


def observation_paths(directory, design, selection=None):
    from .mixture import admission_order

    keys = admission_order(directory, design["round_observations"])
    if selection is not None:
        chosen = selection["observation_keys"]
        if (Path(selection["collection"]).resolve() != directory or not chosen
                or len(set(chosen)) != len(chosen) or not set(chosen).issubset(keys)):
            raise ValueError("Selected observations must be unique admissions from the declared collection.")
        keys = chosen
    if "cycle_round" in design:
        policy = design["checkpoint"]
        for flight in sorted({key.rsplit("-", 1)[0] for key in keys}):
            conditions = read(directory / "flights" / flight / "conditions.json")
            if (conditions["split"] != "dagger_train" or conditions["checkpoint"] != policy["checkpoint"]
                    or conditions["checkpoint_epoch"] != policy["epoch"]):
                raise ValueError(f"Observation source does not match its collection policy: {directory}/{flight}")
    return [directory / "samples" / (key + ".npz") for key in keys]


def run(spec, folder, publish, *, wait_for_collection=False):
    datasets = [(ROOT / directory).resolve(strict=True) for directory in
                [*spec.get("preceding_collections", []), spec["collection"]]]
    designs = [read(directory / "design.json") for directory in datasets]
    dataset, design = datasets[-1], designs[-1]
    collection_path = Path(design["checkpoint"]["collection"]).resolve(strict=True)
    interval = tomllib.loads(collection_path.read_text())["dataset"]["poll_interval_s"] if wait_for_collection else None
    stopped = (folder / "STOP").exists
    for directory, manifest in zip(datasets, designs, strict=True):
        if (manifest["checkpoint"]["collection"] != design["checkpoint"]["collection"] or
                manifest["horizon_s"] != design["horizon_s"]):
            raise ValueError("All DAgger rounds must use the same expert and prediction contract.")
        if not collection_ready(directory, manifest, interval=interval, stopped=stopped, publish=publish):
            return
    publish("initializing")
    import numpy as np
    import torch
    from .mixture import LearnerVisits, MixedWindows, draw_epochs, save_membership, validate_epoch_extension
    from .policy import load_policy

    cfg_file = (ROOT / spec["trajectory_config"]).resolve(strict=True)
    settings = tomllib.loads(cfg_file.read_text())
    if (cfg_file.parent / settings["sources"]["collection_config"]).resolve() != collection_path:
        raise ValueError("The initialization and the replay source must share the visual contract.")
    _, collection_cfg, runtime, source, *_ = load(collection_path)
    from microfly_flyvis.config import load_config
    from tools.dual_quintic_expert.model import factory_builder
    from tools.expert_posttraining.dataset import ExpertCollection
    from tools.local_scenario_expert.workflow import paired_components
    from tools.teacher_training.training import train

    source_checkpoint = Path(design["checkpoint"]["checkpoint"]).resolve(strict=True)
    saved, navigation, _ = load_policy(design["checkpoint"])
    model_cfg = load_config(Path(runtime["paths"]["model_config"]))
    trajectory, dynamics = saved["identity"]["trajectory"], saved["identity"]["dynamics"]
    training = settings["training"]
    training["epochs"] = len(spec["mixture"]["dagger_prefix"])
    settings["run"]["output"] = str(folder)
    settings["sources"]["warm_start"] = str(source_checkpoint)
    if (settings["model"] != saved["identity"]["settings"]["model"] or training["stage"] != "trajectory"
            or not training["retain_epoch_checkpoints"]):
        raise ValueError("Expected the isolated trajectory-training model contract.")
    torch.set_num_threads(training["cpu_threads"])
    architecture, windows_cls, objective_cls = paired_components(
        collection_cfg, settings["model"]["scoring"], training_stage=training["stage"])
    publish("original_cache_index")
    original = ExpertCollection(source, model_cfg)
    if original.provenance["contract"] != saved["identity"]["cache"]["contract"]:
        raise ValueError("Original FlyVis cache and the starting checkpoint disagree.")
    total_original = int(original.offsets[-1])
    selection = None
    if "observation_selection" in spec:
        if len(datasets) != 1:
            raise ValueError("An observation selection refers to one recorded collection.")
        selection_path = (ROOT / spec["observation_selection"]).resolve(strict=True)
        selection = read(selection_path)
    paths = [path
             for directory, manifest in zip(datasets, designs, strict=True)
             for path in observation_paths(directory, manifest, selection)]
    total_dagger = len(paths)
    draws = draw_epochs(spec["mixture"], total_original, total_dagger, training["seed"],
                        epoch_offset=spec.get("epoch_offset", 0))
    keys = [path.stem for path in paths]
    if len(set(keys)) != len(keys):
        raise ValueError("Two policy rounds claim the same observation ID.")
    replay = np.unique(np.concatenate(draws))
    members = folder / "members.npz"
    publish("original_expert_labels", distinct_original=len(replay))
    original_windows = windows_cls(original, replay, "train")
    publish("reading_dagger_cache", observations=total_dagger)
    horizon = trajectory["fixed_duration_s"]
    grid = np.linspace(0, horizon, collection_cfg["dataset"]["trajectory_sample_count"])
    visits = LearnerVisits(paths, grid, settings["model"]["candidate_count"], training["cpu_threads"])
    mixed = MixedWindows(original_windows, visits, draws, spec["mixture"]["dagger_prefix"])
    sources = dict(sequence_config=(source / collection_cfg["dataset"]["sequence"]).resolve(strict=True))
    geometry_settings = tomllib.loads(sources["sequence_config"].read_text())["loss"]
    objective = objective_cls(original, sources, runtime, geometry_settings)
    objective.data.manifest["scene_sources"].update({
        scene: dict(file=scene, enforce_bounds=True) for scene in np.unique(visits.labels["scene_id"]).tolist()})
    if objective.quality.envelope.dynamics != dynamics:
        raise ValueError("The expert and starting checkpoint use different vehicle dynamics.")
    identity = dict(schema="fixed_axis_dagger_supervised_replay_v1", initialization="trajectory_and_scorer_warm_start",
                    settings=settings, cache=original.provenance, trajectory=trajectory, dynamics=dynamics,
                    loss=settings["loss"], optimizer=settings["optimizer"], pretrained_navigation_loaded=True,
                    source_checkpoint=str(source_checkpoint), source_trajectory_checkpoint=str(navigation),
                    collection=str(dataset), admission_log=file_identity(dataset / "expert-audit.jsonl"),
                    source_epoch=design["checkpoint"]["epoch"], trajectory_epoch=design["checkpoint"]["trajectory_epoch"],
                    mixture=spec["mixture"], membership_file=str(members), **objective.identity_fields)
    if selection is not None:
        identity["observation_selection"] = str(selection_path)
    continued = "scoring_checkpoint" in design["checkpoint"]
    if "cycle_round" in spec:
        identity.update(cycle_round=spec["cycle_round"], epoch_offset=spec["epoch_offset"],
                        policy=design["checkpoint"], replay_sources=[
                            dict(directory=str(directory), policy=manifest["checkpoint"],
                                 observations=manifest["round_observations"],
                                 admissions=file_identity(directory / "expert-audit.jsonl"))
                            for directory, manifest in zip(datasets, designs, strict=True)])
    ident_file = folder / "identity.json"
    if ident_file.is_file():
        previous = read(ident_file)
        if previous != identity:
            validate_epoch_extension(previous, identity)
    save_membership(members, keys, draws)
    save_json(ident_file, identity)

    def inherit(model, baseline, cfg, trajectory, dynamics):
        model.load_state_dict(baseline["model"], strict=True)
        model.set_training_stage(cfg["training"]["stage"])
        return dict(pretrained_navigation_loaded=True, trajectory_epoch=design["checkpoint"]["trajectory_epoch"],
                    frozen_scoring_epoch=design["checkpoint"].get("scoring_epoch", design["checkpoint"]["epoch"]),
                    scoring_trainable=False, optimizer_initialization="previous_policy_adamw" if continued else "fresh_adamw")

    factory = factory_builder(saved, folder, settings, model_type=architecture, prepare_model=inherit,
                              initialization=identity["initialization"])
    return train({"train": mixed}, {"train": mixed}, model_cfg, trajectory, dynamics, training,
                 settings["optimizer"], settings["loss"], folder, identity, stopped,
                 publish, resume=True, model_factory=factory, objective_fn=objective, execution=settings["execution"],
                 validate_resume=validate_epoch_extension, initial_optimizer=saved["optimizer"] if continued else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--wait-for-collection", action="store_true",
                        help="Start training when this campaign commits its full round.")
    args = parser.parse_args()
    spec = read_config(args.config)
    folder = (ROOT / spec["output"]) / "training"
    folder.mkdir(parents=True, exist_ok=True)
    def publish(phase, **details):
        save_json(folder / "status.json", dict(phase=phase, pid=os.getpid(), unix_s=time.time(), **details), sync=False)
    with (folder / "finetune.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, lambda *_: (folder / "STOP").touch())
        try:
            run(spec, folder, publish, wait_for_collection=args.wait_for_collection)
        except Exception as exc:
            publish("failed", error=str(exc))
            raise


if __name__ == "__main__":
    main()
