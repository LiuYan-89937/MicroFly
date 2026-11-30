import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .__main__ import ROOT, read, read_config
from .cycles import CycleRunner, fresh_quota, record_plan, round_plan


class CycleContractTest(unittest.TestCase):
    def setUp(self):
        self.spec = read_config(ROOT/"configs/fixed-axis-dagger-cycles.toml")

    def test_all_policy_handoffs_and_restart(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            config = root/"test.json"
            config.write_text(json.dumps(dict(self.spec, output=str(root/"run"))))
            cycle = CycleRunner(config)
            launched = []

            def run_stage(module, args, log):
                spec = read(args[1])
                if module.endswith(".finetune"):
                    parent = Path(spec["output"])
                    training = parent/"training"
                    (training/"checkpoints").mkdir(parents=True)
                    plan = cycle.plans[spec["cycle_round"]-1]
                    rollout = read(parent/"rollout.json")
                    self.assertEqual(spec["preceding_collections"], rollout["preceding_collections"])
                    self.assertEqual(len(spec["preceding_collections"]), plan["round"]-1)
                    self.assertTrue(all(old+new == self.spec["samples_per_epoch"] for old,new in
                                        zip(spec["mixture"]["original_random"],spec["mixture"]["dagger_prefix"],strict=True)))
                    (training/"identity.json").write_text(json.dumps(dict(cycle_round=plan["round"],
                        source_checkpoint=rollout["collection_policy"]["checkpoint"],mixture=spec["mixture"])))
                    (training/"report.json").write_text(json.dumps(dict(status="complete",completed_epochs=plan["epochs"],
                        processed_labels=plan["samples_per_epoch"]*plan["epochs"])))
                    (training/"checkpoints"/f'epoch-{plan["epochs"]:04d}.pt').touch()
                else:
                    folder = Path(args[3])
                    folder.mkdir()
                    idx = spec["cycle_round"]
                    policy = spec["collection_policy"]
                    expected = (cycle.initial["checkpoint"] if idx == 1 else
                                read(cycle.root/f"round-{idx-1:02d}"/"handoff.json")["trained_policy"])
                    self.assertEqual(policy["checkpoint"],expected)
                    (folder/"design.json").write_text(json.dumps({"checkpoint":policy}))
                    quota = read(Path(args[5]))
                    leaves = [dict(r, accepted=r["target"]) for r in quota["leaves"]]
                    (folder/"progress.json").write_text(json.dumps(dict(status="complete",reused=0,
                        target=spec["round_observations"],counts=dict(accepted=spec["round_observations"]),leaves=leaves)))
                launched.append(module)
                return True

            with patch.object(cycle,"run_child",side_effect=run_stage):
                cycle.run()
                self.assertEqual(len(launched),2*self.spec["rounds"])
                cycle.run()
                self.assertEqual(len(launched),2*self.spec["rounds"])
                self.assertEqual(read(cycle.root/"status.json")["phase"],"complete")

    def test_each_state_and_speed_band_balanced_every_round(self):
        calibration = read(ROOT/self.spec["state_calibration"])
        for index in range(1,self.spec["rounds"]+1):
            quota = fresh_quota(calibration,self.spec["new_observations"],index)
            for band in range(len(quota["speed_edges_mps"])-1):
                rows = [r for r in quota["leaves"] if r["band"] == band]
                totals = [sum(r["target"] for r in rows if r["state"] == state) for state in calibration["state_order"]]
                self.assertLessEqual(max(totals)-min(totals),1)
                self.assertEqual(sum(totals),500)
                self.assertEqual([r["target"] for r in rows if r["side"]],[42,42])

    def test_completed_schedule_can_only_grow_by_whole_rounds(self):
        def schedule(spec):
            return dict(config=spec, initial_policy={"epoch":23},
                        rounds=[round_plan(spec,i+1) for i in range(spec["rounds"])])

        with TemporaryDirectory() as temp:
            path = Path(temp)/"plan.json"
            before = schedule(dict(self.spec, rounds=5))
            after = schedule(dict(self.spec, rounds=6))
            record_plan(path,before)
            with self.assertRaises(ValueError):
                record_plan(path,schedule(dict(self.spec,rounds=6,epochs_per_round=4)))
            self.assertEqual(read(path),before)
            record_plan(path,after)
            self.assertEqual(read(path)["rounds"][-1]["original_per_epoch"],8000)
            with self.assertRaises(ValueError):
                record_plan(path,before)
            self.assertEqual(read(path),after)
