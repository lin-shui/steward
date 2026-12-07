"""Exact comparison of saved frames with archived output."""

import json
import math
from pathlib import Path

import numpy as np

from ..scene import frame_filename


def _render_manifest(directory: Path) -> dict | None:
    path = directory.parent / 'manifest.json'
    if directory.name == 'frames' and path.is_file():
        return json.loads(path.read_text())
    return None


def _capture_metadata(
    directory: Path, manifest: dict | None,
) -> tuple[str, str, dict[str, str]] | None:
    archive = directory / 'result.json'
    if manifest is not None:
        episode, mode = manifest['episode'], manifest['render_mode']
        inputs = manifest['input_sha256'].items()
    elif archive.is_file():
        result = json.loads(archive.read_text()).get('input_manifest')
        if result is None:
            return None
        episode = result['episode']
        mode = result.get('render_mode')
        if mode is None:
            mode = f"MODE{result['mode']}"
        inputs = [(entry['path'], entry['sha256']) for entry in result['inputs']]
    else:
        return None
    by_name = {Path(path).name: sha for path, sha in inputs}
    if len(by_name) != len(inputs):
        raise ValueError(f'Ambiguous input file names in capture metadata for {directory}')
    return episode, mode, by_name


def compare(reference: Path, candidate: Path) -> dict:
    manifest = _render_manifest(candidate)
    expected_run = _capture_metadata(reference, _render_manifest(reference))
    actual_run = _capture_metadata(candidate, manifest)
    verified = None
    if expected_run is not None and actual_run is not None:
        if expected_run[:2] != actual_run[:2]:
            raise ValueError('Reference and candidate episode or render mode differ')
        if expected_run[2] != actual_run[2]:
            raise ValueError('Reference and candidate input digests differ')
        verified = dict(episode=actual_run[0], render_mode=actual_run[1], hashed_inputs=len(actual_run[2]))
    candidates = sorted(path for path in candidate.glob('frame*.npz') if path.is_file())
    if manifest is not None and {'frames', 'camera_order'} <= manifest.keys():
        required = {
            frame_filename(step, camera)
            for step in manifest['frames']
            for camera in manifest['camera_order']
        }
    else:
        required = {path.name for path in reference.glob('frame*.npz') if path.is_file()}
    missing = sorted(required - {path.name for path in candidates})
    if missing:
        raise ValueError(f"Missing candidate frames {', '.join(missing)}")
    if not candidates:
        raise ValueError(f'No rendered frames in {candidate}')

    rows = []
    for actual in candidates:
        expected = reference / actual.name
        with np.load(expected) as base, np.load(actual) as test:
            row = {'file': actual.name, 'fields': {}}
            for field in ('rgb', 'triangle_raw', 'depth_raw_bits'):
                key_base = 'triangle_local' if field == 'triangle_raw' and 'triangle_local' in base else field
                key_test = 'triangle_local' if field == 'triangle_raw' and 'triangle_local' in test else field
                a, b = base[key_base], test[key_test]
                if a.shape != b.shape:
                    raise ValueError(f'Shape mismatch in {actual.name} for {field}: {a.shape} versus {b.shape}')
                unequal = int(np.count_nonzero(a != b))
                key = 'triangle_local' if 'triangle_local' in (key_base, key_test) else field
                row['fields'][key] = dict(
                    unequal=unequal, same_dtype=a.dtype == b.dtype, exact=unequal == 0 and a.dtype == b.dtype,
                )
                if field == 'rgb':
                    delta = a.astype(np.float64) - b.astype(np.float64)
                    mse = float(np.mean(delta ** 2))
                    row['rgb_mae'] = float(np.mean(np.abs(delta)))
                    row['rgb_psnr_db'] = 10 * math.log10(255 ** 2 / mse) if mse else None
            rows.append(row)
    return dict(matched_metadata=verified, frames=len(rows), all_exact=all(
        field['exact'] for row in rows for field in row['fields'].values()
    ), rows=rows)
