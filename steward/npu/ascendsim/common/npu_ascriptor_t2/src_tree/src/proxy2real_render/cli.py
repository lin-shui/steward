"""Render and compare Ascriptor camera batches on Ascend."""

import argparse
from dataclasses import replace
import hashlib
from importlib.metadata import version
from itertools import groupby
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from .ascrip_kernels.layout import BATCH_MAX_VIEWS
from .loaders.calvin import BENCHMARK as CALVIN
from .loaders.calvin import Episode as CalvinEpisode
from .loaders.guava import Snapshot
from .loaders.mujoco import BENCHMARKS as MUJOCO_BENCHMARKS, Episode
from .loaders.robotwin import BENCHMARK as ROBOTWIN
from .loaders.robotwin import Episode as RoboTwinEpisode
from .loaders.sapien import BENCHMARKS as SAPIEN_BENCHMARKS
from .loaders.sapien import SAPIEN2_BENCHMARKS, Episode as SapienEpisode
from .runtime.device import monitor_card
from .scene import frame_filename


BENCHMARKS = tuple(sorted((*MUJOCO_BENCHMARKS, *SAPIEN_BENCHMARKS, CALVIN, ROBOTWIN, 'guava')))


def add_run_arguments(parser):
    parser.add_argument('--benchmark', choices=BENCHMARKS, required=True)
    parser.add_argument('--mode', choices=('t2',), default='t2', help='T2 textured clay for the selected benchmark')
    parser.add_argument('--pairs-root', type=Path, required=True)
    parser.add_argument('--scenes-root', type=Path, help='Material-pack root for bench_pairs episodes')
    parser.add_argument('--texture-map', type=Path, help='ManiSkill2 or SimplerEnv texture relocation manifest')
    parser.add_argument('--episode', required=True, help='Episode ID or Guava snapshot path')
    parser.add_argument('--frames', nargs='+', type=int, required=True)
    parser.add_argument('--camera', action='append', help='Repeat to choose cameras. Defaults to episode order.')
    parser.add_argument('--card', type=int, required=True, help='Physical Ascend card on the host')
    parser.add_argument('--ascriptor-vendor', type=Path, required=True, help='Installed ACLNN vendor directory')
    parser.add_argument('--output', type=Path, required=True, help='New result directory')
    parser.add_argument('--cache-dir', type=Path, default=Path.home() / '.cache' / 'robocasa-render')


def parse_args(argv):
    root = argparse.ArgumentParser(description=__doc__, prog='proxy2real-render')
    commands = root.add_subparsers(dest='command', required=True)
    commands.add_parser('list', help='List supported benchmarks and modes')
    add_run_arguments(commands.add_parser('render', help='Render and save frames'))
    bench = commands.add_parser('bench', help='Time warmed rendering through device synchronization')
    add_run_arguments(bench)
    bench.add_argument('--warmup-frames', nargs='+', type=int, required=True)
    bench.add_argument('--repeats', type=int, default=1)
    comparison = commands.add_parser('compare', help='Compare saved arrays with an archived capture')
    comparison.add_argument('--reference', type=Path, required=True)
    comparison.add_argument('--candidate', type=Path, required=True)
    comparison.add_argument('--output', type=Path)
    args = root.parse_args(argv)
    if args.command in ('render', 'bench'):
        if args.card < 0:
            root.error('--card must be nonnegative')
        if args.benchmark not in ('guava', ROBOTWIN) and args.scenes_root is None:
            root.error('--scenes-root is required for bench_pairs episodes')
        if args.texture_map is not None and args.benchmark not in SAPIEN2_BENCHMARKS:
            root.error('--texture-map is supported for ManiSkill2 and SimplerEnv')
    if args.command == 'bench' and args.repeats < 1:
        root.error('--repeats must be positive')
    return args


def set_runtime(args, output):
    for directory in (output / 'ascend_logs', output / 'tmp'):
        directory.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        ASCEND_RT_VISIBLE_DEVICES=str(args.card),
        ASCEND_LAUNCH_BLOCKING='0',
        TORCH_DEVICE_BACKEND_AUTOLOAD='0',
        OMP_NUM_THREADS='2',
        MKL_NUM_THREADS='2',
        OPENBLAS_NUM_THREADS='2',
        ASCEND_PROCESS_LOG_PATH=str(output / 'ascend_logs'),
        ASCEND_WORK_PATH=str(output / 'tmp'),
        TMPDIR=str(output / 'tmp'),
    )


def file_sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_result(path: Path, result: dict):
    with path.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')


def _camera_batches(views):
    for _, same_size in groupby(views, key=lambda view: (view.height, view.width)):
        group = tuple(same_size)
        for first in range(0, len(group), BATCH_MAX_VIEWS):
            yield group[first:first + BATCH_MAX_VIEWS]


def draw(episode, renderer, step, cameras):
    start = time.perf_counter()
    frame = episode.frame(step, cameras)
    view_batches = tuple(_camera_batches(frame.views))
    batches = [renderer.prepare_views(replace(frame, views=views)) for views in view_batches]
    renderer.synchronize()
    ready = time.perf_counter()
    images = tuple(image for views in batches for image in renderer.render(views))
    end = time.perf_counter()
    return dict(step=step, view_prepare_s=ready - start, render_sync_s=end - ready, step_s=end - start,
                camera_batch_sizes=[len(views) for views in view_batches]), images


def save_images(images, step: int, output: Path):
    import numpy as np

    start = time.perf_counter()
    arrays = [image.to_host() for image in images]
    copied = time.perf_counter()
    saved = []
    for image, payload in zip(images, arrays, strict=True):
        filename = frame_filename(step, image.camera)
        np.savez_compressed(output / 'frames' / filename, **payload)
        saved.append(dict(camera=image.camera, file=filename))
    return dict(output_copy_s=copied - start, write_s=time.perf_counter() - copied, images=saved)


def capture(args) -> int:
    output, cache = args.output.resolve(), args.cache_dir.resolve()
    output.mkdir(parents=True)
    set_runtime(args, output)
    vendor = args.ascriptor_vendor.resolve()
    library = vendor / 'op_api/lib/libcust_opapi.so'
    if not library.is_file():
        raise ValueError(f'No ACLNN operator library in {vendor}')
    os.environ['ASCEND_CUSTOM_OPP_PATH'] = str(vendor)

    from .ascrip_kernels.layout import SHADE_BLOCK, TILE_SIZE

    if args.benchmark == 'guava':
        episode = Snapshot(args.pairs_root.resolve(), args.episode)
    elif args.benchmark == CALVIN:
        episode = CalvinEpisode(args.pairs_root.resolve(), args.scenes_root.resolve(), args.episode)
    elif args.benchmark == ROBOTWIN:
        episode = RoboTwinEpisode(args.pairs_root.resolve(), args.episode)
    elif args.benchmark in SAPIEN_BENCHMARKS:
        episode = SapienEpisode(args.pairs_root.resolve(), args.scenes_root.resolve(), args.episode,
                                benchmark=args.benchmark,
                                texture_map=args.texture_map.resolve() if args.texture_map is not None else None)
    else:
        episode = Episode(args.pairs_root.resolve(), args.scenes_root.resolve(), args.episode,
                          benchmark=args.benchmark)
    cameras = tuple(args.camera or episode.cameras.keys())
    if set(cameras) - episode.cameras.keys() or len(set(cameras)) != len(cameras):
        raise ValueError(f'Choose distinct camera names from {", ".join(episode.cameras)}')
    if not cameras:
        raise ValueError('Choose at least one camera')
    saving = args.command == 'render'
    warmup = [] if saving else args.warmup_frames
    repeats = 1 if saving else args.repeats
    if any(not 0 <= step < episode.steps for step in (*warmup, *args.frames)):
        raise ValueError(f'Frame outside the saved range 0–{episode.steps - 1}')
    if saving and len(set(args.frames)) != len(args.frames):
        raise ValueError('Choose distinct frames for render')

    source = Path(__file__).resolve().parent
    input_hashes = {str(path): file_sha256(path) for path in episode.input_files()}
    code_hashes = {str(path.relative_to(source)): file_sha256(path) for path in sorted(source.rglob('*.py'))}
    if saving:
        (output / 'frames').mkdir()

    records = []
    with monitor_card(args.card, output / 'device_processes.jsonl', cache) as monitor:
        from .pipeline import Renderer

        start = time.perf_counter()
        renderer = Renderer(episode, vendor)
        renderer.synchronize()
        setup_s = time.perf_counter() - start
        for step in warmup:
            monitor.check()
            draw(episode, renderer, step, cameras)
        with (output / 'timings.jsonl').open('x') as log:
            for repetition in range(repeats):
                for step in args.frames:
                    monitor.check()
                    timing, images = draw(episode, renderer, step, cameras)
                    timing['repeat'] = repetition
                    if saving:
                        timing.update(save_images(images, step, output))
                    log.write(json.dumps(timing) + '\n')
                    log.flush()
                    records.append(timing['step_s'])

    image_sizes = {image.camera: tuple(image.rgb.shape[:2]) for image in images}
    same_size = len(set(image_sizes.values())) == 1
    batch_sizes = timing['camera_batch_sizes']
    report = dict(
        protocol=args.command, benchmark=episode.benchmark, episode=episode.id, mode=args.mode,
        camera_order=cameras, image_size=image_sizes[cameras[0]] if same_size else None,
        frames=args.frames, warmup_frames=warmup, repeats=repeats, variant='ascriptor-batched',
        render_mode=getattr(episode, 'render_mode', 'MODE1'),
        physical_card=args.card, logical_device='npu:0',
        precision='FP32 inputs', depths='IEEE 754 float32 encoded in depth_raw_bits',
        id_fields=dict(triangle_raw='Scene-local original triangle ID'),
        setup_s=setup_s, measured_steps=len(records), median_step_s=median(records),
        same_card_samples=monitor.samples, worker_samples=monitor.worker_samples, worker_pid=monitor.pid,
        runtime=dict(python=sys.version.split()[0], packages={
            package: version(package) for package in ('numpy', 'torch', 'torch-npu')
        }, ascend_toolkit=os.environ.get('ASCEND_TOOLKIT_HOME'),
           ascend_launch_blocking=os.environ['ASCEND_LAUNCH_BLOCKING']),
        render_parameters=dict(
            tile_size=TILE_SIZE, shade_block=SHADE_BLOCK, shared_aclnn_workspace=True,
            slot_capacity=renderer.slot_capacity, entry_capacity=renderer.entry_capacity,
            packet_capacity=renderer.packet_capacity,
        ),
        ascriptor_first_stage=1, ascriptor_last_stage=9, ascriptor_device_chain=True,
        ascriptor_batch_size=max(batch_sizes), ascriptor_lod_sample_fused=True,
        ascriptor_shade_sample_fused=isinstance(episode, (SapienEpisode, RoboTwinEpisode, CalvinEpisode)),
        camera_batch_sizes=batch_sizes,
        ascriptor_vendor=str(vendor), ascriptor_lib_sha256=file_sha256(library),
        input_sha256=input_hashes, code_sha256=code_hashes,
    )
    if not same_size:
        report['camera_image_sizes'] = image_sizes
    if isinstance(episode, RoboTwinEpisode):
        report['raster_size'] = [episode.raster_height, episode.raster_width]
    write_result(output / 'manifest.json', report)
    print(json.dumps({key: report[key] for key in ('protocol', 'variant', 'measured_steps', 'same_card_samples')}),
          flush=True)
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        if args.command == 'list':
            print(json.dumps({benchmark: ['t2'] for benchmark in BENCHMARKS}, indent=2))
            return 0
        if args.command == 'compare':
            from .runtime.compare import compare

            result = compare(args.reference, args.candidate)
            if args.output is not None:
                write_result(args.output, result)
            print(json.dumps(result, indent=2))
            return 0 if result['all_exact'] else 1
        return capture(args)
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        print(f'proxy2real-render: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
