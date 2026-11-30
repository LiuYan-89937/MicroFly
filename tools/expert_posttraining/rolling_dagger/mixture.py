"""Cumulative closed-loop admissions and independently sampled original demonstrations."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
from microfly.artifacts import atomic_write


def admission_order(folder, count):
    """The teacher log records admission order even when flights finish out of order."""
    committed = {p.stem for p in (folder / "samples").glob("*.json")}
    ordered = {}
    with (folder / "expert-audit.jsonl").open() as stream:
        for line in stream:
            observation = json.loads(line)
            key = f"{observation['flight']}-{observation['decision']:06d}"
            if observation["accepted"] and key in committed:
                ordered.setdefault(key, None)
    if len(committed) != count or len(ordered) != count:
        raise ValueError("The committed observations and the teacher admission log disagree.")
    return list(ordered)


def draw_epochs(settings, original_count, dagger_count, seed, *, epoch_offset=0):
    prefixes = settings["dagger_prefix"]
    originals = settings["original_random"]
    if (not prefixes or len(originals) != len(prefixes) or sorted(prefixes) != prefixes
            or prefixes[0] <= 0 or prefixes[-1] != dagger_count
            or not all(0 < n <= original_count for n in originals)):
        raise ValueError("Invalid mixture sizes for the available original and DAgger pools.")
    return [
        np.random.default_rng(np.random.SeedSequence([seed, epoch])).choice(original_count, n, replace=False)
        for epoch, n in enumerate(originals, start=epoch_offset + 1)
    ]


def validate_epoch_extension(previous, current):
    """Permit new epochs only when every existing epoch and learning setting is identical."""
    old_count = previous["settings"]["training"]["epochs"]
    training = current["settings"]["training"]
    new_count = training["epochs"]
    previous_plan, next_plan = previous["mixture"], current["mixture"]
    if (new_count <= old_count or previous_plan.keys() != next_plan.keys()
            or any(len(values) != old_count for values in previous_plan.values())
            or any(len(values) != new_count for values in next_plan.values())):
        raise ValueError("DAgger continuation requires an append-only epoch schedule.")
    prefix = dict(current, mixture={key: values[:old_count] for key, values in next_plan.items()},
                  settings=dict(current["settings"], training=dict(training, epochs=old_count)))
    if prefix != previous:
        raise ValueError("DAgger continuation changed an existing epoch or its learning settings.")
    return dict(kind="epoch_extension", previous_epochs=old_count, planned_epochs=new_count)


def save_membership(path, dagger_keys, draws):
    plan = dict(dagger_admission_keys=np.asarray(dagger_keys),
                **{f"original_epoch_{i}": rows for i, rows in enumerate(draws, 1)})
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            count = len(old.files) - 1
            expected = {"dagger_admission_keys"} | {f"original_epoch_{i}" for i in range(1, count + 1)}
            if (not 0 < count <= len(draws) or set(old.files) != expected
                    or any(not np.array_equal(old[key], plan[key]) for key in expected)):
                raise ValueError("Stored DAgger membership differs from the configured schedule.")
            if count == len(draws):
                return
    atomic_write(path, lambda stream: np.savez(stream, **plan))


def read_visit(path, time_grid, modes):
    record = json.loads(path.with_suffix(".json").read_text())
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_allclose(archive["teacher_time_s"], time_grid)
        # Expert motion is relative to the true exposure body. The network receives the
        # onboard attitude and velocity separately, exactly as it did during this visit.
        pva = np.stack([archive[key] for key in (
            "teacher_position_body_m", "teacher_velocity_body_mps", "teacher_acceleration_body_mps2")], axis=1)
        n = len(record["labels"])
        if not 0 < n <= modes or pva.shape != (n, 3, len(time_grid), 3):
            raise ValueError(f"Invalid admitted expert shapes at {path}")
        padded = np.zeros((modes, *pva.shape[1:]), dtype=pva.dtype)
        padded[:n] = pva
        free = archive["free_axis_path"]
        if free.item() != record["free_axis_path"] or (free.item() and n != 1):
            raise ValueError(f"Invalid free-axis annotation at {path}")
        labels = dict(
            world_from_body=archive["true_world_from_body"], input_world_from_body=archive["world_from_body"],
            origin_world_m=np.asarray(record["truth"]["position"]), goal_body_m=archive["direction_body"][0],
            velocity_body_mps=archive["initial_velocity_body_mps"], acceleration_body_mps2=archive["initial_acceleration_body_mps2"],
            height_offset_m=archive["height_offset_m"][0], cross_track_m=archive["cross_track_m"][0],
            desired_speed_mps=archive["desired_speed_mps"].reshape(1), duration_s=time_grid[-1],
            expert_mask=np.arange(modes) < n, expert_pva=padded, free_axis_path=free)
        visual = {name: archive[name][0] for name in ("features", "coverage")}
    return labels, visual, record["scene"]


class LearnerVisits:
    def __init__(self, paths, time_grid, modes, workers):
        self.labels, self.visual = {}, {}
        scenes = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(paths), workers * 4):
                block = paths[start:start + 4 * workers]
                loaded = pool.map(lambda path: read_visit(path, time_grid, modes), block)
                for index, (labels, visual, scene) in enumerate(loaded, start):
                    for values, arrays in ((labels, self.labels), (visual, self.visual)):
                        for name, value in values.items():
                            if name not in arrays:
                                arrays[name] = np.empty((len(paths), *np.shape(value)), dtype=np.asarray(value).dtype)
                            arrays[name][index] = value
                    scenes.append(scene)
        self.labels["scene_id"] = np.asarray(scenes)


class MixedWindows:
    """Sample membership is fixed per epoch, and the existing trainer shuffles its batch order."""
    def __init__(self, original, visits, epoch_rows, prefixes):
        self.original = original
        self.visits = visits
        self.epoch_rows = epoch_rows
        self.prefixes = prefixes
        self.cache = original.features()
        self.arrays = self.cache.arrays
        if self.arrays.keys() != visits.visual.keys():
            raise ValueError("The two sources have different frozen visual fields.")
        for field, array in self.arrays.items():
            if (array.shape[1:], array.dtype) != (visits.visual[field].shape[1:], visits.visual[field].dtype):
                raise ValueError(f"Incompatible visual field {field}")
        self.set_epoch(1)

    def set_epoch(self, epoch):
        # original.rows is the sorted union of the original cache row IDs needed by this run.
        old = np.searchsorted(self.original.rows, self.epoch_rows[epoch - 1])
        new = len(self.original) + np.arange(self.prefixes[epoch - 1])
        self.active = np.concatenate((old, new))

    def __len__(self):
        return len(self.active)

    def take(self, indices):
        return self.gather(indices, visual=True)

    def supervision(self, indices):
        return self.gather(indices, visual=False)

    def input_conditions(self, indices, labels):
        return dict(self.original.input_conditions(indices, labels), world_from_body=labels["input_world_from_body"])

    def gather(self, indices, *, visual):
        rows = self.active[indices]
        old = rows < len(self.original)
        new_rows = rows[~old] - len(self.original)
        target = self.visits.visual if visual else self.visits.labels
        old_rows = rows[old]
        if visual:
            original = self.cache.take(old_rows)
        else:
            original = self.original.supervision(old_rows)
            original["input_world_from_body"] = original["world_from_body"]
        result = {}
        for key, values in target.items():
            a, b = original[key], values[new_rows]
            mixed = np.empty((len(rows), *a.shape[1:]), dtype=np.result_type(a, b))
            mixed[old], mixed[~old] = a, b
            result[key] = mixed
        return result
