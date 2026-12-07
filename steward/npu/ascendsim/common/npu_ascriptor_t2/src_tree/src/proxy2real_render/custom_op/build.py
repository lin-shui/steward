"""Compile and install the packaged AscendC project with CANN."""

import argparse
import os
from pathlib import Path
from shutil import copytree
import subprocess
import sys


_PROJECT = Path(__file__).with_name("project")
_BUILD_AND_INSTALL = """
cann_path=$1
install_dir=$2
if [ -f "$cann_path/bin/setenv.bash" ]; then
    source "$cann_path/bin/setenv.bash"
fi
export ASCEND_HOME_PATH="$cann_path"
export BASE_LIBS_PATH="$cann_path"
bash build.sh
for package in build_out/custom_*.run; do
    bash "$package" --install-path="$install_dir"
done
"""


def build(output, cann_path):
    output = output.resolve()
    project = output / "project"
    install = output / "custom_op"
    if project.exists() or install.exists():
        raise ValueError(f"Choose a new build output directory: {output}")
    copytree(_PROJECT, project)
    install.mkdir()

    env = os.environ.copy()
    env.pop("CC", None)
    env.pop("CXX", None)
    env.setdefault("ASCEND_CUSTOM_OPP_PATH", "")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    log = output / "build.log"
    try:
        with log.open("w") as stream:
            subprocess.run(
                ["bash", "-ec", _BUILD_AND_INSTALL, "robocasa-build",
                 str(Path(cann_path).resolve()), str(install)],
                cwd=project, env=env, stdout=stream, stderr=subprocess.STDOUT,
                check=True, timeout=3600,
            )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"CANN build or install failed. See {log}") from exc

    vendor = install / "vendors/customize"
    if not (vendor / "op_api/lib/libcust_opapi.so").is_file():
        raise RuntimeError(f"CANN vendor library is missing. See {log}")
    return vendor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cann-path", default=os.environ.get("ASCEND_HOME_PATH"))
    args = parser.parse_args()
    if not args.cann_path:
        parser.error("Set ASCEND_HOME_PATH or pass --cann-path")
    print(f"Installed vendor: {build(args.output, args.cann_path)}")


if __name__ == "__main__":
    main()
