"""Prepare the frozen visual initialization used by expert collection and pretraining."""
import argparse
from pathlib import Path

from microfly.artifacts import save_tensors
from microfly_fixed_axis import build_model, load_profile
from microfly_flyvis.config import load_config
from tools.base_online_finetune.sequence_model import SequencePrimitiveModel


def prepare(profile_path, visual_config, output):
    profile = load_profile(profile_path)
    visual = load_config(visual_config)
    model = build_model(profile, visual.graph)
    if output.exists():
        raise FileExistsError(output)
    trajectory = {key: profile['trajectory'][key] for key in ('duration_range_s', 'initial_duration_s')}
    trajectory['representation'] = SequencePrimitiveModel.representation
    # Only the frozen circuit is imported by the trajectory training factory.
    circuit = {f'flyvis.circuit.{name}': value for name, value in model.flyvis.circuit.state_dict().items()}
    save_tensors(output, {'model': circuit, 'identity': {'dynamics': profile['dynamics'], 'trajectory': trajectory}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--visual-config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.profile, args.visual_config, args.output)


if __name__ == '__main__':
    main()
