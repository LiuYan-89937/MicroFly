"""Admit complete state groups from the calibrated, simulation-only DAgger campaign."""
from bisect import bisect_right
from collections import Counter
import json
import math
import os
from pathlib import Path
import shutil

from microfly.artifacts import atomic_write, save_json


def read(path):
    return json.loads(path.read_text())


def leaf(row):
    return row["band"], row["state"], row["side"]


def axis_side(cross):
    return "L" if cross >= 0 else "R"


def capture_cells(states, speed_band, flight, episode):
    """Resolve the capture quota at launch, including the original snapshot when replaying a flight."""
    states = set(states)
    episode = Path(episode)
    campaign = episode.parent.parent
    source_flight = campaign / "flights" / episode.stem
    snapshot = source_flight / "capture" / "quota.json"
    if snapshot.is_file():
        record = read(snapshot)
        if record["speed_band"] != speed_band:
            raise ValueError("Capture quota speed band differs from the recorded episode.")
        return {tuple(cell) for cell in record["open_cells"]}
    progress = campaign / "progress.json"
    if flight == source_flight and progress.is_file():
        return {(row["state"], row["side"]) for row in read(progress)["leaves"]
                if row["band"] == speed_band and row["state"] in states and row["missing"] > 0}
    return {(state, side) for state in states
            for side in (("L", "R") if state == "transition" else ("",))}


def eligible_for_capture(cells, cross, axis_band):
    """Keep both neighbours of any possible transition, including those needed to classify singletons."""
    if ("tracking", "") in cells:
        return True
    if abs(cross) <= axis_band:
        return ("straight", "") in cells or ("enter", "") in cells
    return (("hold", "") in cells or ("recover", "") in cells
            or ("transition", axis_side(cross)) in cells)


def link_once(source, target):
    try:
        os.link(source, target)
    except FileExistsError:
        if not source.samefile(target):
            raise ValueError(f"Two observations would occupy {target}")


def classified_groups(records, commands, clearance, definition, execution_s):
    """Classify audited decisions in exposure order. A transition uses two slots."""
    band_limit = definition["tracking_limits_m"]
    axis_band = definition["axis_band_m"]
    margin = definition["tracking_margin_m"]
    times = [cmd["applied"] for cmd in commands]
    visits = []
    for key, row in sorted(records, key=lambda item: item[1]["decision"]):
        band, decision, stamp = row["speed_band"], row["decision"], row["exposure_s"]
        cross, free = row["cross_track_m"], row["free_axis_path"]
        side = axis_side(cross)
        outside = abs(cross) > axis_band
        tracking_error = None
        lost_clearance = False
        index = bisect_right(times, stamp) - 1
        if index >= 0:
            cmd = commands[index]
            if 0 < cmd["ref"] < decision and stamp - times[index] <= execution_s:
                truth = row["truth"]["position"]
                tracking_error = math.dist(truth[:2], cmd["p"][:2])
                lost_clearance = clearance(truth) < margin <= clearance(cmd["p"])
        if lost_clearance or (tracking_error is not None and tracking_error >= band_limit[band]):
            state = "tracking"
        elif free:
            state = "recover" if outside else "straight"
        else:
            state = "hold" if outside else "enter"
        visits.append(dict(key=key, decision=decision, band=band, side=side, state=state,
                           outside=outside, free=free))

    index = 0
    while index < len(visits):
        current = visits[index]
        index += 1
        if not current["free"] and current["outside"] and index < len(visits):
            after = visits[index]
            if (after["decision"] == current["decision"] + 1 and after["free"] and after["outside"]
                    and after["side"] == current["side"]):
                yield dict(band=current["band"], state="transition", side=current["side"],
                           ids=[current["key"], after["key"]])
                index += 1
                continue
        yield dict(band=current["band"], state=current["state"], side="", ids=[current["key"]])


class StateQuota:
    def __init__(self, path, output, execution_s):
        self.path = path.resolve(strict=True)
        self.definition = read(self.path)
        source = self.definition.get("source")
        self.old = Path(source).resolve(strict=True) if source else None
        self.execution_s = execution_s
        self.samples = output / "samples"
        self.staging = output / "pending-admissions"
        self.membership = output / "membership"
        for directory in (self.samples, self.staging, self.membership):
            directory.mkdir(parents=True, exist_ok=True)
        self.targets = {leaf(row): row["target"] for row in self.definition["leaves"]}
        self.counts = Counter()
        self.band_counts = Counter()
        if sum(self.targets.values()) != self.definition["target_total"]:
            raise ValueError("State/side targets must add up to the collection size.")
        if self.old is not None:
            if self.old == output or self.old.is_relative_to(output):
                raise ValueError("Collect new visits in a separate directory from the source campaign.")
            self.restore_retained(output)
        elif self.definition["reusable_total"] or (self.membership / "old.json").exists():
            raise ValueError("A fresh policy round may only admit its own rollout observations.")
        for receipt in sorted(self.membership.glob("flight-*.json")):
            document = read(receipt)
            pending = self.staging / document["flight"]
            if pending.exists():
                self.publish(pending, document["groups"])
            self.record(document["groups"])

    def restore_retained(self, output):
        retained = read(self.path.with_name("retained-old-groups.json"))
        if Path(retained["source"]).resolve() != self.old:
            raise ValueError("Quota and retained membership use different rollouts.")
        old_counts = Counter()
        old_keys = set()
        for group in retained["groups"]:
            old_counts[leaf(group)] += len(group["ids"])
            old_keys.update(group["ids"])
        if (len(old_keys) != self.definition["reusable_total"] or old_counts.total() != len(old_keys)
                or any(old_counts[leaf(r)] != r["retained"] for r in self.definition["leaves"])):
            raise ValueError("Old membership does not match the calibrated quotas.")
        baseline = self.membership / "old.json"
        identity = dict(source=str(self.old), quota=str(self.path), leaves=self.definition["leaves"])
        if baseline.is_file():
            if read(baseline) != identity:
                raise ValueError("Existing admissions belong to a different quota definition.")
        else:
            for key in sorted(old_keys):
                self.link_observation(self.old / "samples", key)
            # The training loader joins the teacher audit to the selected sample IDs.
            old_audit = self.old / "expert-audit.jsonl"
            def copy_audit(stream):
                with old_audit.open("rb") as source:
                    shutil.copyfileobj(source, stream)
            atomic_write(output / "expert-audit.jsonl", copy_audit)
            save_json(baseline, identity)
        self.record(retained["groups"])

    def link_observation(self, directory, key, *, replay_receipt=False):
        for ext in (".npz", ".json"):
            source, target = directory / (key + ext), self.samples / (key + ext)
            # A crash while releasing staging may leave only the published link.
            if replay_receipt and not source.exists() and target.is_file():
                continue
            link_once(source, target)

    def record(self, groups):
        for group in groups:
            key, count = leaf(group), len(group["ids"])
            self.counts[key] += count
            self.band_counts[group["band"]] += count
            if self.counts[key] > self.targets[key]:
                raise ValueError(f"Overfilled DAgger stratum {key}")

    def open_states(self, band):
        return sorted({state for (b, state, side), size in self.targets.items()
                       if b == band and self.counts[b, state, side] < size})

    def stage(self, commit, key, request, result, inputs):
        pending = self.staging / request["flight"]
        if request["quota_eligible"] and not (pending / (key + ".json")).exists():
            commit(pending, key, request, result, inputs)

    def publish(self, pending, groups):
        for group in groups:
            for key in group["ids"]:
                self.link_observation(pending, key, replay_receipt=True)
        # Only this campaign's unpublished temporary copies live in this directory.
        shutil.rmtree(pending)

    def finish_ready(self, flights, active_flights, active_jobs):
        for pending in sorted(self.staging.iterdir()):
            flight = pending.name
            if flight in active_flights or flight in active_jobs:
                continue
            folder = flights / flight
            if next((folder / "capture/requests").glob("*.json"), None) is not None:
                continue
            records = [(p.stem, read(p)) for p in sorted(pending.glob("*.json"))]
            if not records:
                continue
            from tools.simulation.closed_loop import ObstacleClearance
            scene = read(folder / "scene.json")
            radius = read(folder / "conditions.json")["map"]["body_radius_m"]
            geometry = ObstacleClearance(scene["geometry"][1:], radius)
            def clearance(point):
                _, gap = geometry.nearest(point)
                return math.inf if gap is None else gap
            with (folder / "commands.jsonl").open() as stream:
                commands = [json.loads(line) for line in stream if line.strip()]
            groups = []
            for group in classified_groups(records, commands, clearance, self.definition, self.execution_s):
                key = leaf(group)
                if self.counts[key] + len(group["ids"]) <= self.targets[key]:
                    self.record([group])
                    groups.append(group)
            # Commit both members of a transition together; interrupted file links are replayed.
            save_json(self.membership / f"flight-{flight}.json",
                      dict(flight=flight, qualified=len(records), groups=groups))
            self.publish(pending, groups)

    def report(self):
        return [dict(band=b, state=s, side=side, target=size, accepted=self.counts[b, s, side],
                     missing=size-self.counts[b, s, side]) for (b, s, side), size in self.targets.items()]
