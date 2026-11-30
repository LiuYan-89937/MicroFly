#!/usr/bin/env python3
"""Launch the installed PX4 and Gazebo with the libraries used by this macOS SITL profile."""
import json
import os
from pathlib import Path
import sys


SOURCE = Path(__file__).resolve()
SETTINGS = SOURCE.parents[2] / "configs/simulation/gazebo.json"


def prepare(bin_dir, px4_bin):
    """Expose the installed build's PX4 command aliases beside the Gazebo launcher."""
    if not (px4_bin / "px4").is_file():
        raise FileNotFoundError(px4_bin / "px4")
    bin_dir.mkdir(parents=True, exist_ok=True)
    links = {"gz": SOURCE, "px4": SOURCE}
    for executable in px4_bin.glob("px4-*"):
        links[executable.name] = executable if executable.suffix == ".sh" else SOURCE
    for name, destination in links.items():
        link = bin_dir / name
        target = os.path.relpath(destination, bin_dir) if destination == SOURCE else str(destination)
        if link.is_symlink() and link.readlink() == Path(target):
            continue
        link.symlink_to(target)


def main():
    profile = json.loads(SETTINGS.read_text())
    px4_bin = (SOURCE.parents[2] / profile["px4_build"]).resolve() / "bin"
    command = Path(sys.argv[0]).name
    if command == SOURCE.name:
        if sys.argv[1:] != ["--prepare"]:
            raise SystemExit("Use --prepare to install the SITL command aliases.")
        prepare(SOURCE.parent / "bin", px4_bin)
        return

    host = profile["macos"]
    libraries = host["core_libraries"]
    if command == "gz":
        inherited = os.environ.get("DYLD_LIBRARY_PATH", "").split(os.pathsep)
        libraries = list(dict.fromkeys(path for path in [*libraries, *inherited] if path))
        binary = host["ruby"]
        argv = ["ruby", host["gz_script"], *sys.argv[1:]]
    else:
        binary = px4_bin / "px4"
        argv = [command, *sys.argv[1:]]
    os.environ["DYLD_LIBRARY_PATH"] = os.pathsep.join(libraries)
    os.execv(binary, argv)


if __name__ == "__main__":
    main()
