"""Run a persistent, simulation-only DAgger campaign with asynchronous expert labeling."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import tomllib

import numpy as np

from microfly.artifacts import save_json
from tools.expert_posttraining.configuration import require_storage
from tools.simulation.configuration import gazebo_settings, host_environment, read_profile, runtime_arguments

ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(path.read_text())


def read_config(path):
    return read(path) if path.suffix == ".json" else tomllib.loads(path.read_text())


@dataclass
class Flight:
    process: subprocess.Popen
    band: int
    requests: Path


class Campaign:
    def __init__(self, config, output, pilot_sessions, state_quota=None):
        self.output, self.pilot_sessions = output, pilot_sessions
        self.config = config
        self.reference = read(ROOT / config["reference_design"])
        self.rollout = config["rollout"]
        from .policy import resolve_policy
        self.model = resolve_policy(config.get("collection_policy") or self.reference["models"]["score-23"], ROOT)
        self.simulation = read_profile(ROOT / self.rollout["simulation_profile"])["simulation"]
        self.environment = host_environment(self.simulation)
        self.collection = Path(self.model["collection"])
        self.training = tomllib.loads(self.collection.read_text())
        self.target = config["round_observations"]
        self.nominal_speeds = np.asarray(self.reference["speeds_mps"])
        self.edges = np.r_[self.nominal_speeds[0], (self.nominal_speeds[:-1] + self.nominal_speeds[1:]) / 2,
                           self.nominal_speeds[-1]]
        for name in ("flights", "episodes", "samples"):
            directory = output / name
            directory.mkdir(parents=True, exist_ok=True)
            setattr(self, name, directory)
        self.state_quota = None
        previous = sorted(self.episodes.glob("*.json"))
        for prior in config.get("preceding_collections", []):
            previous.extend((Path(prior) / "episodes").glob("*.json"))
        self.bands = Counter()
        if state_quota:
            from .state_quota import StateQuota
            if pilot_sessions:
                raise ValueError("A state quota needs production-speed sampling.")
            require_storage(self.training, self.output)
            self.state_quota = StateQuota(state_quota, output, self.reference["execution_interval_s"])
            definition = self.state_quota.definition
            if definition["speed_edges_mps"] != self.edges.tolist():
                raise ValueError("Quota speed bands do not match the parent policy rollout.")
            self.target = definition["target_total"]
            self.quota = np.array([sum(r["target"] for r in definition["leaves"] if r["band"] == i)
                                   for i in range(len(self.nominal_speeds))])
            self.bands = self.state_quota.band_counts
            if self.state_quota.old is not None:
                previous += sorted((self.state_quota.old / "episodes").glob("*.json"))
        else:
            self.quota = np.full(len(self.nominal_speeds), self.target // len(self.nominal_speeds))
            self.quota[:self.target % len(self.nominal_speeds)] += 1
            for path in self.samples.glob("*.json"):
                self.bands[read(path)["speed_band"]] += 1
        exclusions = self.reference["maps"].values()
        self.used_seeds = {row["seed"] for row in exclusions}
        self.used_seeds.update(read(p)["case"]["map_parameters"]["map_seed"] for p in previous)
        self.next_episode = max((int(p.stem) for p in previous), default=0) + 1
        self.counts = Counter(accepted=self.bands.total())
        self.initial_count = self.counts["accepted"]
        self.workers, self.pending = {}, {}
        self.worlds = []
        self.rig = None
        self.group_size = self.rollout.get("aircraft_per_world", 1)
        slots = self.rollout["simulation_instances"]
        if (not slots or len(set(slots)) != len(slots) or any(s not in range(10) for s in slots)
                or not 1 <= self.group_size <= len(slots)):
            raise ValueError("Specify distinct supported SITL instances and a valid group size.")
        if self.group_size > 1:
            from tools.expert_posttraining.configuration import load
            load(self.collection)
            self.rig = gazebo_settings()
        self.finished_requests = set(self.flights.glob("*/capture/requests"))
        self.sessions = 0
        self.started = time.monotonic()
        self.last_report = None
        self.stopping = False

    def audit_weights(self):
        import torch
        from .policy import load_policy

        torch.set_num_threads(self.training["rendering"]["cpu_threads_per_worker"])
        scoring = Path(self.model.get("scoring_checkpoint", self.model["checkpoint"])).resolve()
        registered = {(ROOT / policy["checkpoint"]).resolve() for policy in self.reference["models"].values()}
        if scoring not in registered:
            raise ValueError("The rollout must retain a scoring checkpoint registered in the campaign reference.")
        _, _, frozen_count = load_policy(self.model)
        design = dict(self.config, checkpoint=self.model, round_observations=self.target,
                      horizon_s=self.reference["prediction_horizon_s"], execution_s=self.reference["execution_interval_s"],
                      speed_edges_mps=self.edges.tolist(), speed_band_quotas=self.quota.tolist(), frozen_tensors=frozen_count)
        if self.state_quota:
            design["state_quota"] = str(self.state_quota.path)
            design.pop("original_data_fraction", None)
        path = self.output / "design.json"
        if path.is_file() and read(path) != design:
            raise ValueError("Collection policy or sampling design changed in an existing campaign.")
        save_json(path, design)

    def episodes_for(self, slots):

        from tools.simulation.forest import make_case, OccupiedEndpoint
        from tools.simulation.forest import ROUTES
        from tools.simulation.forest import warmup_gap
        from tools.local_scenario_expert.planar_modules import approach_range

        if len(slots) > len(ROUTES):
            raise ValueError("A shared forest needs a distinct flight direction per aircraft.")
        first = self.next_episode
        rng = np.random.default_rng(np.random.SeedSequence([self.rollout["seed"], first]))
        deficits = self.quota - np.array([self.bands[i] for i in range(len(self.quota))])
        active = Counter(flight.band for flight in self.workers.values())
        if self.state_quota:
            deficits = deficits / np.array([1 + active[i] for i in range(len(deficits))])
        else:
            for i, count in active.items():
                deficits[i] -= count
        # Comparable cruise times in one world limit idle time after the first vehicle finishes.
        band = int(np.argmax(deficits))
        flights = []
        for number in range(first, first + len(slots)):
            this_band = (number - 1) % len(self.nominal_speeds) if self.pilot_sessions else band
            speed = (self.nominal_speeds[this_band] if self.pilot_sessions
                     else rng.uniform(self.edges[this_band], self.edges[this_band + 1]))
            flights.append((number, this_band, speed))
        headings = rng.choice(tuple(ROUTES), len(slots), replace=False)
        dataset = self.training["dataset"]
        def admissible(seed, number, heading, speed):
            start, goal = ROUTES[heading]
            try:
                case = make_case(seed, start, goal, f"dagger-{number:05d}")
            except OccupiedEndpoint:
                return None
            geometry = case["map_parameters"]
            conflicts = geometry["straight_body_conflicts"]
            if len(conflicts) < self.rollout["minimum_axis_conflicts"]:
                return None
            body = geometry["body_radius_m"]
            first_approach = min(
                obstacle["station_m"] - np.sqrt((obstacle["radius_m"] + body)**2 - obstacle["lateral_m"]**2)
                for obstacle in conflicts
            )
            if first_approach < approach_range(self.training["crossing"], speed)[0]:
                return None
            if warmup_gap(case, speed * (dataset["horizon_s"] / 2 + dataset["history_s"])) < dataset["minimum_body_clearance_m"]:
                return None
            geometry["first_axis_obstacle_approach_m"] = float(first_approach)
            return case

        while True:
            seed = int(rng.integers(0, 2**32))
            if seed in self.used_seeds:
                continue
            cases = []
            for (number, _, speed), heading in zip(flights, headings, strict=True):
                case = admissible(seed, number, heading, speed)
                if case is None:
                    break
                cases.append(case)
            if len(cases) == len(flights):
                self.used_seeds.add(seed)
                break
        batch = {}
        for slot, (number, band, speed), heading, case in zip(slots, flights, headings, cases, strict=True):
            episode = dict(number=number, split="dagger_train", case=case, speed_mps=float(speed),
                           frequency_hz=1 / self.reference["execution_interval_s"], heading=heading,
                           cadence_anchor_mps=float(self.nominal_speeds[band]), noise_seed=int(rng.integers(0, 2**32)),
                           dagger=dict(self.rollout, speed_band=band, heading=heading,
                                       minimum_body_clearance_m=dataset["minimum_body_clearance_m"],
                                       nearby_obstacle_m=self.training["pilot"]["nearby_obstacle_m"],
                                       axis_band_m=self.training["fixed_axis"]["axis_band_m"]))
            if self.state_quota:
                episode["dagger"]["open_states"] = self.state_quota.open_states(band)
            path = self.episodes / f"{number:05d}.json"
            save_json(path, episode, indent=None, sync=False)
            batch[slot] = path, band
        self.sessions += len(batch)
        self.next_episode += len(batch)
        return batch

    def launch(self, slot, episode, band, world):
        path = self.flights / episode.stem
        command = [sys.executable, "-u", "-m", "tools.simulation.runner", str(path), "--rolling-dagger",
                   "--training-episode", str(episode), "--checkpoint", self.model["checkpoint"],
                   "--training-collection", str(self.collection), "--horizontal-only", "--localization", "external_vision",
                   "--sitl-instance", str(slot)]
        if world is not None:
            command += ["--shared-world", str(world.directory)]
        if not self.rollout.get("retain_px4_ulog", True):
            command += ["--temporary-px4-log"]
        command.extend(runtime_arguments(self.simulation))
        with (self.flights / f"{episode.stem}.log").open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, env={**os.environ, **self.environment,
                "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        self.workers[slot] = Flight(process, band, path / "capture" / "requests")
        print(f"Started session {episode.stem}, band {band}, PX4 {slot}, PID {process.pid}", flush=True)

    def schedule(self):
        from .shared_world import FleetWorld
        slots = self.rollout["simulation_instances"]
        occupied = set(self.workers).union(*(w.members.keys() for w in self.worlds))
        for index in range(0, len(slots), self.group_size):
            group = slots[index:index + self.group_size]
            if occupied.intersection(group):
                continue
            if self.pilot_sessions:
                group = group[:max(0, self.pilot_sessions - self.sessions)]
            if not group:
                continue
            batch = self.episodes_for(group)
            world = None
            if len(batch) > 1:
                members = {s: self.flights / p.stem for s, (p, _) in batch.items()}
                directory = self.output / "worlds" / next(iter(members.values())).name
                world = FleetWorld(directory, members, self.rig, self.environment)
                self.worlds.append(world)
            for slot, (episode, band) in batch.items():
                self.launch(slot, episode, band, world)

    def maintain_worlds(self):
        for world in self.worlds.copy():
            live = world.members.keys() & self.workers.keys()
            if not live:
                world.close()
                self.worlds.remove(world)
                continue
            try:
                if world.server is None and len(live) < len(world.members):
                    raise RuntimeError("A vehicle exited before all rigs were ready.")
                world.start_if_ready()
                if world.server is not None and world.server.poll() is not None:
                    raise RuntimeError(f"The shared Gazebo server exited with {world.server.returncode}.")
                for slot in world.running_slots - live:
                    world.retire(slot)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, AssertionError) as error:
                print(f"Shared world {world.directory.name}: {error}", flush=True)
                for slot in live:
                    self.workers[slot].process.send_signal(signal.SIGINT)
                world.close()
                self.worlds.remove(world)

    def reap(self):
        for slot, flight in list(self.workers.items()):
            code = flight.process.poll()
            if code is not None:
                self.finished_requests.add(flight.requests)
                del self.workers[slot]
                self.counts["sessions_completed" if code == 0 else "session_errors"] += 1
                print(f"PX4 slot {slot} exited {code}", flush=True)

    def dispatch(self, pool, solve):
        if len(self.pending) >= self.rollout["teacher_workers"]:
            return
        jobs = []
        live_requests = {flight.requests for flight in self.workers.values()}
        for directory in self.finished_requests | live_requests:
            requests = list(directory.glob("*.json"))
            if not requests:
                self.finished_requests.discard(directory)
            for path in requests:
                if path not in self.pending:
                    request = read(path)
                    jobs.append((request["tag"] != "intervention", request["request_unix_s"], path, request))
        for _, _, path, request in sorted(jobs)[:self.rollout["teacher_workers"] - len(self.pending)]:
            self.pending[path] = pool.submit(solve, request), request

    def collect(self, commit, audit):
        for path, (future, request) in list(self.pending.items()):
            if not future.done():
                continue
            result = future.result()
            self.counts["teacher_requests"] += 1
            if result["labels"]:
                band = request["speed_band"]
                key = f'{request["flight"]}-{path.stem}'
                self.counts["admitted_by_teacher"] += 1
                if self.state_quota:
                    self.state_quota.stage(commit, key, request, result, path.with_suffix(".npz"))
                elif (self.counts["accepted"] < self.target and self.bands[band] < self.quota[band]
                        and not (self.samples / (key + ".json")).exists()):
                    commit(self.samples, key, request, result, path.with_suffix(".npz"))
                    self.bands[band] += 1
                    self.counts["accepted"] += 1
                    self.counts["labels"] += len(result["labels"])
                    if len(result["labels"]) == 2:
                        self.counts["dual"] += 1
            else:
                self.counts["rejected"] += 1
            if request["tag"] == "intervention":
                # Flight can proceed as soon as all labels pass the expert audit.
                save_json(path.parents[1] / "replies" / path.name, result, indent=None, sync=False)
            audit.write(json.dumps(dict(flight=request["flight"], decision=request["decision"],
                tag=request["tag"], speed_mps=request["speed_mps"], expert_s=result["expert_wall_s"],
                latency_s=time.time()-request["request_unix_s"], accepted=len(result["labels"]),
                raw_routes=result["raw_routes"], admitted_routes=result["admitted_routes"],
                rejection=result.get("rejection")), allow_nan=False)+"\n")
            path.unlink()
            path.with_suffix(".npz").unlink()
            del self.pending[path]
        if self.state_quota:
            active = {flight.requests.parents[1].name for flight in self.workers.values()}
            jobs = {request["flight"] for _, request in self.pending.values()}
            self.state_quota.finish_ready(self.flights, active, jobs)
            self.counts["accepted"] = self.bands.total()

    def report(self, state):
        now = time.monotonic()
        if state == "collecting" and self.last_report is not None and now - self.last_report < self.training["dataset"]["poll_interval_s"]:
            return
        self.last_report = now
        elapsed = now - self.started
        row = dict(status=state, target=self.target, seconds=elapsed, counts=dict(self.counts),
                   speed_band_counts=dict(self.bands), new_observations=self.counts["accepted"]-self.initial_count,
                   observations_per_hour=(self.counts["accepted"]-self.initial_count)*3600/max(elapsed, 0.01),
                   workers={slot: flight.process.pid for slot, flight in self.workers.items()},
                   shared_worlds={w.directory.name: dict(slots=sorted(w.running_slots),
                       gazebo_pid=w.server.pid if w.server else None) for w in self.worlds},
                   teacher_jobs_in_flight=len(self.pending), pid=os.getpid())
        if self.state_quota:
            row.update(reused=self.state_quota.definition["reusable_total"],
                       accepted_topup=self.counts["accepted"]-self.state_quota.definition["reusable_total"],
                       missing=self.target-self.counts["accepted"], leaves=self.state_quota.report())
        save_json(self.output / "progress.json", row, sync=False)
        print(json.dumps(row), flush=True)
        require_storage(self.training, self.output)

    def signal_stop(self, *_):
        self.stopping = True

    def run(self):
        from .label import commit, initialize, solve

        self.audit_weights()
        signal.signal(signal.SIGTERM, self.signal_stop)
        signal.signal(signal.SIGINT, self.signal_stop)
        os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        with TemporaryDirectory(prefix="microfly-dagger-teacher-") as work:
            with ProcessPoolExecutor(max_workers=self.rollout["teacher_workers"], initializer=initialize,
                    initargs=(self.collection, work, self.rollout["teacher_scene_cache"])) as pool, (
                    self.output / "expert-audit.jsonl").open("a", buffering=1) as audit:
                try:
                    while not self.stopping:
                        self.reap()
                        self.maintain_worlds()
                        self.collect(commit, audit)
                        self.dispatch(pool, solve)
                        self.report("collecting")
                        if self.counts["accepted"] >= self.target:
                            break
                        self.schedule()
                        if self.pilot_sessions and self.sessions >= self.pilot_sessions and not self.workers and not self.pending:
                            break
                        time.sleep(self.rollout["poll_s"])
                finally:
                    for flight in self.workers.values():
                        if not (flight.requests.parents[1] / "result.json").exists():
                            flight.process.send_signal(signal.SIGINT)
                    for flight in self.workers.values():
                        try:
                            flight.process.wait(timeout=self.rollout["teacher_timeout_s"])
                        except subprocess.TimeoutExpired:
                            flight.process.terminate()
                            try:
                                flight.process.wait(timeout=self.rollout["teacher_timeout_s"])
                            except subprocess.TimeoutExpired:
                                flight.process.kill()
                                flight.process.wait()
                    self.reap()
                    for world in self.worlds:
                        world.close()
                state = ("complete" if self.counts["accepted"] >= self.target else
                         "paused" if self.stopping else "pilot_complete")
                self.report(state)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--pilot-sessions", type=int)
    cli.add_argument("--state-quota", type=Path, help="Retained membership and outstanding state/side quotas")
    args = cli.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Campaign(read_config(args.config), output, args.pilot_sessions, args.state_quota).run()


if __name__ == "__main__":
    main()
