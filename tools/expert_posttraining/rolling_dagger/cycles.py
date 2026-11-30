"""Collect with M[r-1], aggregate its expert labels, then train M[r] before the next rollout."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from microfly.artifacts import save_json
from .__main__ import ROOT, read, read_config
from .policy import resolve_policy


def record(path, payload):
    if path.is_file():
        if read(path) != payload:
            raise ValueError(f"Existing cycle manifest disagrees with the requested run: {path}")
    else:
        save_json(path, payload)


def record_plan(path, schedule):
    """Allow more policy rounds while preserving the recorded experiment and its full prefix."""
    if path.exists():
        previous = read(path)
        if previous == schedule:
            return
        count = previous["config"]["rounds"]
        prefix = dict(schedule, config=dict(schedule["config"], rounds=count),
                      rounds=schedule["rounds"][:count])
        if count >= schedule["config"]["rounds"] or prefix != previous:
            raise ValueError(f"Only additional rounds may be appended to the existing cycle plan: {path}")
    save_json(path, schedule)


def round_plan(spec, index):
    rounds, amount, size, epochs = (spec[key] for key in
                                    ("rounds", "new_observations", "samples_per_epoch", "epochs_per_round"))
    if not (1 <= index <= rounds and amount > 0 and epochs > 0 and rounds * amount < size):
        raise ValueError("Invalid policy cycle or insufficient original-replay budget.")
    total = index * amount
    return dict(round=index, new_observations=amount, cumulative_dagger=total, original_per_epoch=size-total,
                samples_per_epoch=size, epochs=epochs, epoch_offset=(index-1)*epochs)


def fresh_quota(calibration, amount, index):
    """Give every state equal weight within each speed band, retaining complete left/right pairs."""
    bands = len(calibration["speed_edges_mps"])-1
    per_band, spare = divmod(amount, bands)
    if spare:
        raise ValueError("The number of observations must divide equally over speed bands.")
    states = calibration["state_order"]
    leaves = []
    for band in range(bands):
        sides = {state:[r["side"] for r in calibration["leaves"] if r["band"] == band and r["state"] == state]
                 for state in states}
        singles = [state for state in states if sides[state] == [""]]
        targets = {}
        for state in states:
            if state in singles:
                continue
            if set(sides[state]) != {"L", "R"} or len(sides[state]) != 2:
                raise ValueError(f"Unexpected side labels for {state} in speed band {band}")
            # Each side is measured in adjacent pairs of decisions.
            unit = 2 * len(sides[state])
            targets[state] = unit * round(per_band / (len(states)*unit))
        base, extra = divmod(per_band-sum(targets.values()), len(singles))
        for i, state in enumerate(singles):
            targets[state] = base + int((i-band-index+1) % len(singles) < extra)
        if min(targets.values()) <= 0:
            raise ValueError("The per-band quota is too small to cover every state.")
        leaves.extend(dict(band=band, state=state, side=side, target=targets[state]//len(sides[state]))
                      for state in states for side in sides[state])
    return {**{k:calibration[k] for k in ("speed_edges_mps", "tracking_limits_m", "tracking_margin_m", "axis_band_m")},
            "target_total":amount, "reusable_total":0, "leaves":leaves}


def finished_collection(directory, amount, policy):
    path = directory / "progress.json"
    if not path.is_file() or read(path)["status"] != "complete":
        return False
    receipt, design = read(path), read(directory / "design.json")
    if (design["checkpoint"] != policy or receipt["counts"]["accepted"] != amount or receipt["target"] != amount
            or receipt["reused"] != 0 or sum(r["accepted"] for r in receipt["leaves"]) != amount
            or any(r["accepted"] != r["target"] for r in receipt["leaves"])):
        raise ValueError(f"Invalid completed policy collection at {directory}")
    return True


def finished_training(directory, plan, source):
    training = directory / "training"
    path = training / "report.json"
    if not path.is_file() or read(path)["status"] != "complete":
        return False
    report, identity = read(path), read(training / "identity.json")
    checkpoint = training / "checkpoints" / f'epoch-{plan["epochs"]:04d}.pt'
    if (not checkpoint.is_file() or report["completed_epochs"] != plan["epochs"]
            or report["processed_labels"] != plan["epochs"]*plan["samples_per_epoch"]
            or identity["cycle_round"] != plan["round"] or identity["source_checkpoint"] != source
            or identity["mixture"]["dagger_prefix"] != [plan["cumulative_dagger"]]*plan["epochs"]
            or identity["mixture"]["original_random"] != [plan["original_per_epoch"]]*plan["epochs"]):
        raise ValueError(f"Inconsistent policy handoff at {directory}")
    return True


class CycleRunner:
    def __init__(self, config):
        self.spec = read_config(config)
        self.root = (ROOT / self.spec["output"]).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.base = read_config(ROOT / self.spec["collection_config"])
        reference = read(ROOT / self.base["reference_design"])
        initial, = reference["models"].values()
        self.initial = resolve_policy(initial, ROOT)
        self.plans = [round_plan(self.spec, r+1) for r in range(self.spec["rounds"])]
        self.calibration = read(ROOT / self.spec["state_calibration"])
        self.stop = self.root / "STOP"
        self.child = None
        self.phase = {}

    def publish(self, phase, **fields):
        save_json(self.root/"status.json", dict(**self.phase, phase=phase, pid=os.getpid(),
                  unix_s=time.time(), **fields), sync=False)

    def pause(self, *_):
        self.stop.touch()
        if self.child is not None and self.child.poll() is None:
            self.child.terminate()

    def run_child(self, module, args, log):
        with log.open("a") as stream:
            self.child = subprocess.Popen([sys.executable, "-u", "-m", module, *map(str, args)],
                                          cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            try:
                while self.child.poll() is None:
                    if self.stop.exists():
                        self.child.terminate()
                        break
                    try:
                        self.child.wait(timeout=self.base["rollout"]["teacher_timeout_s"])
                    except subprocess.TimeoutExpired:
                        pass
                code = self.child.wait()
            finally:
                self.child = None
        if self.stop.exists():
            return False
        if code:
            raise RuntimeError(f"{module} exited {code}. See {log}")
        return True

    def run(self):
        record_plan(self.root/"plan.json", dict(config=self.spec, initial_policy=self.initial, rounds=self.plans))
        policy = self.initial
        previous = []
        for plan in self.plans:
            index, epochs = plan["round"], plan["epochs"]
            directory = self.root / f"round-{index:02d}"
            directory.mkdir(exist_ok=True)
            quota_file = directory / "state-quota.json"
            record(quota_file, fresh_quota(self.calibration, plan["new_observations"], index))
            collection = directory / "collection"
            self.phase = dict(round=index, collection=str(collection), training=str(directory/"training"),
                              policy=policy["checkpoint"], plan=plan)
            if self.stop.exists():
                return
            collector = {k:v for k,v in self.base.items() if k != "original_data_fraction"}
            collector.update(rollout=dict(self.base["rollout"], **self.spec["rollout"]),
                             round_observations=plan["new_observations"], collection_policy=policy,
                             cycle_round=index, preceding_collections=previous.copy())
            learner = dict(collection=str(collection), preceding_collections=previous.copy(),
                           output=str(directory), cycle_round=index, epoch_offset=plan["epoch_offset"],
                           trajectory_config=self.spec["trajectory_config"],
                           mixture=dict(dagger_prefix=[plan["cumulative_dagger"]]*epochs,
                                        original_random=[plan["original_per_epoch"]]*epochs))
            record(directory/"rollout.json", collector)
            record(directory/"finetune.json", learner)
            if not finished_collection(collection, plan["new_observations"], policy):
                self.publish("collecting")
                if not self.run_child("tools.expert_posttraining.rolling_dagger",
                                      ["--config",directory/"rollout.json","--output",collection,
                                       "--state-quota",quota_file], directory/"collection.log"):
                    return
                if not finished_collection(collection, plan["new_observations"], policy):
                    raise RuntimeError("The collector exited without committing its round.")
            if not finished_training(directory, plan, policy["checkpoint"]):
                self.publish("training")
                if not self.run_child("tools.expert_posttraining.rolling_dagger.finetune",
                                      ["--config",directory/"finetune.json"], directory/"train.log"):
                    return
                if not finished_training(directory, plan, policy["checkpoint"]):
                    raise RuntimeError("The trainer exited before the policy handoff.")
            previous.append(str(collection))
            checkpoint = directory / "training" / "checkpoints" / f"epoch-{epochs:04d}.pt"
            record(directory/"handoff.json", dict(round=index, rollout_policy=policy["checkpoint"],
                   trained_policy=str(checkpoint), training_collections=previous.copy(), plan=plan))
            policy = dict(self.initial, checkpoint=str(checkpoint), epoch=epochs,
                          scoring_checkpoint=self.initial["checkpoint"], scoring_epoch=self.initial["epoch"])
        self.publish("complete", final_policy=policy["checkpoint"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", required=True, type=Path)
    args = cli.parse_args()
    runner = CycleRunner(args.config)
    with (runner.root/"pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, runner.pause)
        try:
            runner.run()
            if runner.stop.exists():
                runner.publish("paused")
        except Exception as exc:
            runner.publish("failed", error=str(exc))
            raise


if __name__ == "__main__":
    main()
