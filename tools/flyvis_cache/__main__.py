"""Export the frozen FlyVis circuit from the official optic-flow checkpoint."""
import argparse
from pathlib import Path

from .pretrained import import_pretrained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True).add_parser("import-pretrained")
    command.add_argument("--model-dir", type=Path, required=True)
    command.add_argument("--reference-graph", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import_pretrained(args.model_dir, args.reference_graph, args.output)


if __name__ == "__main__":
    main()
