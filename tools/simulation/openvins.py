"""Run one registered evaluation episode with the M6 OpenVINS/PX4 profile."""
import argparse
import json
import os
from pathlib import Path
import sys
from .configuration import DEFAULT_PROFILE, ROOT, handoff_arguments, host_environment, read_profile, runtime_arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", help="Case ID from the evaluation suite, e.g. map-68-se-0p5")
    parser.add_argument("destination", type=Path, help="New directory for this episode")
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--sitl-instance", type=int, choices=range(10))
    parser.add_argument("--print-command", action="store_true",
                        help="Resolve the recorded inputs and print the command without launching")
    parser.add_argument('--record-policy-depth', action='store_true',
                        help='Preserve takeoff and navigation depth frames for replay')
    args = parser.parse_args()

    profile = read_profile(args.profile)
    policy, sim = profile["policy"], profile["simulation"]
    suite_path = (ROOT / sim["suite"]).resolve(strict=True)
    cases = json.loads(suite_path.read_text())["cases"]
    if args.case not in cases:
        parser.error(f"Unknown case {args.case!r}. See {suite_path}.")

    episode = (suite_path.parent / cases[args.case]["episode"]).resolve(strict=True)
    collection = str((ROOT / policy["collection"]).resolve(strict=True))
    instance = sim["sitl_instance"] if args.sitl_instance is None else args.sitl_instance
    command = [
        sys.executable, "-u", "-m", "tools.simulation.runner", str(args.destination.resolve()),
        "--evaluation-episode", str(episode),
        "--checkpoint", str((ROOT / policy["checkpoint"]).resolve(strict=True)),
        "--training-collection", collection, "--horizontal-only", "--localization", "external_vision",
        "--sitl-instance", str(instance), "--map-contact", "shadow",
        "--control-attitude-config", collection, *runtime_arguments(sim), *handoff_arguments(sim),
    ]
    if args.record_policy_depth:
        command.append('--record-policy-depth')
    environment = host_environment(sim)
    if args.print_command:
        print(json.dumps(command, ensure_ascii=False, indent=2))
        return
    os.chdir(ROOT)
    os.execve(sys.executable, command, {**os.environ, **environment})


if __name__ == "__main__":
    main()
