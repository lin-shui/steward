# Ascriptor T2: NPU textured-clay renderer

NPU renderer for unlit textured clay (AscendC kernels generated from the Ascriptor DSL), shared by the benchmarks under `<bench>/torch_npu/fast_tex/`. Source commit: 3f801ef87e25036a28ad548a236cb3b723d14034 (also in `SOURCE_COMMIT`).

## Use

1. Build the custom operators: `bash compile.sh` (runs `python -m proxy2real_render.custom_op.build --cann-path ... --output build`; the built vendor package is not part of the repository).
2. Run: `PYTHONPATH=src_tree/src python -m proxy2real_render.cli ...`, or `bash run_speed_npua.sh` for all benchmarks (`benchmarks.json` lists the keys).

Environment: Python 3.11, CANN 8.5.2, torch-npu 2.10; see `../../ENVIRONMENT_NPU.md`. Path variables: `../../PATHS.md`.
