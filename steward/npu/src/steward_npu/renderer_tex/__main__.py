"""Run the unchanged Steward command line with the T2 NPU texture renderer installed.

usage: STEWARD_RENDER_BACKEND=npu_tex NPU_DEVICE=<card> python -m steward_npu.renderer_tex <steward args>
"""

import os
import runpy


def main():
    os.environ.setdefault("STEWARD_RENDER_BACKEND", "npu_tex")
    from .tex_renderer import install

    install()
    runpy.run_module("steward.cli", run_name="__main__")


if __name__ == "__main__":
    main()
