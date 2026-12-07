"""Verify the shared tile-row index through counting and packet packing."""

import argparse
import json
from pathlib import Path

from ascriptor.runtime import OpExec
import torch

from proxy2real_render.ascrip_kernels.layout import (
    Camera, ENTRY_BLOCK, ROW_INDEX_CAPACITY, ROW_INDEX_COUNT_BITS, ROW_INDEX_COUNT_MASK, TILE_COLUMNS,
)
from proxy2real_render.ascrip_kernels.stage03_clip_project.reference import clip_project
from proxy2real_render.ascrip_kernels.stage04_row_spans.reference import Entries
from proxy2real_render.ascrip_kernels.stage05_tile_binning.dsl import (
    robocasa_batch_count_tile_spans,
    robocasa_batch_index_tile_rows,
    robocasa_batch_pack_tile_spans,
    robocasa_batch_scan_tile_packets,
)
from proxy2real_render.ascrip_kernels.stage05_tile_binning.reference import bin_tiles, pack_packets
from proxy2real_render.custom_op.aclnn import _AclBindings
from proxy2real_render.runtime.device import monitor_card


def fixture():
    camera = Camera((1., 1., 0., 0.), 265, 21, 1.)
    vertices = torch.tensor([[248., 4., 2.], [269., 4., 2.], [248., 20., 2.]])
    vertices[:, :2] *= 2
    slots = clip_project(vertices, torch.arange(3).view(1, 3), torch.zeros(1, dtype=torch.long), camera)
    slots = type(slots)(*(field.repeat_interleave(3, dim=0) for field in slots))
    slots.depth[1] += 0.5
    slots.depth[2] += 1.0
    slots.triangle[:] = torch.arange(3, dtype=slots.triangle.dtype)
    capacity = 2 * ENTRY_BLOCK
    tables = torch.zeros((3, 6, capacity), dtype=torch.int32)
    # Every lane in the first block contributes to both rows. The next view
    # includes empty entries, a partially filled tail block, and rows 1 and 2.
    pattern = torch.tensor([0, 1, 1, 2, 0, 2, 2, 2], dtype=torch.int32)
    tables[0, 0, :ENTRY_BLOCK] = pattern.repeat(ENTRY_BLOCK // len(pattern))
    tables[0, 1, :ENTRY_BLOCK] = 6
    tables[0, 2:, :ENTRY_BLOCK] = (8 << 16) | 252
    tables[1, 1, 0] = 6
    tables[1, 4:6, 0] = (4 << 16) | 259
    tables[1, 1, [ENTRY_BLOCK - 1, ENTRY_BLOCK, ENTRY_BLOCK + 3]] = torch.tensor([7, 15, 19], dtype=torch.int32)
    tables[1, 2:4, [ENTRY_BLOCK - 1, ENTRY_BLOCK, ENTRY_BLOCK + 3]] = (9 << 16) | 250
    tables[1, 2, ENTRY_BLOCK + 4] = (1 << 16) | 254  # Beyond the active extent.
    tables[2, :, :ENTRY_BLOCK] = tables[0, :, :ENTRY_BLOCK]  # Empty view.
    extents = torch.zeros((3, 1, 8), dtype=torch.int32)
    extents[:, 0, 0] = torch.tensor([ENTRY_BLOCK, ENTRY_BLOCK + 4, 0])
    split = []
    for view, live in enumerate(extents[:, 0, 0].tolist()):
        slot, y, *span = tables[view, :, :live]
        wrapped = torch.stack(span, dim=1)
        split.append(Entries(slot, y, wrapped & 65535, wrapped >> 16))

    geom = torch.zeros((3, 11, 8), dtype=torch.float32)
    info = torch.zeros((3, 6, 8), dtype=torch.int32)
    data = torch.cat((slots.screen.flatten(1), slots.depth, slots.area[:, None], slots.inv_area[:, None]), dim=1)
    geom[:, :, :3] = data.T
    info[:, 0, :3] = slots.triangle
    return camera, slots, tables, extents, geom, info, split


def check(bind):
    camera, slots, tables, extents, slot_geometry, slot_info, entries = fixture()
    cap = tables.shape[-1]
    index_blocks = cap // ENTRY_BLOCK
    tiles_x, tiles_y = (camera.width + 7) // 8, (camera.height + 7) // 8
    row_pitch = (tiles_y + 7) // 8 * 8
    count_pitch = (tiles_x + TILE_COLUMNS - 1) // TILE_COLUMNS * TILE_COLUMNS
    tiles = tiles_x * tiles_y
    ranges_size = (tiles + 3) // 4 * 8
    views = len(tables)
    args = (cap, index_blocks, tiles_y, row_pitch, views)
    directory, lanes = bind(
        robocasa_batch_index_tile_rows, "RobocasaBatchIndexTileRows", (tables, extents),
        (torch.full((views, index_blocks, row_pitch), -1, dtype=torch.int32),
         torch.full((views, index_blocks, ROW_INDEX_CAPACITY), -1, dtype=torch.int32)), args, 6,
    )
    for view, data in enumerate(entries):
        active = ((data.row[:, None] + torch.arange(4)) // 8).masked_fill(data.width == 0, -1)
        for block, values in enumerate(active.split(ENTRY_BLOCK)):
            if not len(values):
                continue
            offset = 0
            for row in range(row_pitch):
                expected = torch.nonzero((values == row).any(dim=1)).flatten().int()
                record = int(directory[view, block, row])
                assert (record & ROW_INDEX_COUNT_MASK) == len(expected)
                assert (record >> ROW_INDEX_COUNT_BITS) == offset
                assert torch.equal(lanes[view, block, offset:offset + len(expected)].cpu(), expected)
                offset += len(expected)
    assert directory[2].cpu().eq(-1).all()

    jobs = [bin_tiles(data, camera) for data in entries]
    packets = [pack_packets(slots, job, camera) for job in jobs]
    counts, = bind(
        robocasa_batch_count_tile_spans, "RobocasaBatchCountTileSpans", (tables, extents, directory, lanes),
        (torch.empty((views, tiles_y, count_pitch), dtype=torch.int32),),
        (cap, index_blocks, tiles_x, tiles_y, row_pitch, count_pitch, views), 6,
    )
    for view, job in enumerate(jobs):
        cropped = counts[view, :, :tiles_x].cpu().flatten()
        assert torch.equal(cropped, job.offsets.diff().to(torch.int32))

    for packet_cap in (max(int(p.ranges[-1, 1]) for p in packets) + 3, 1, 3, 5):
        ranges, extent = bind(
            robocasa_batch_scan_tile_packets, "RobocasaBatchScanTilePackets", (counts,),
            (torch.empty((views, 1, ranges_size), dtype=torch.int32), torch.empty_like(extents)),
            (tiles_x, tiles_y, count_pitch, ranges_size, packet_cap, views), 3,
        )
        geom_rows, span_rows = 10 * packet_cap, 4 * packet_cap
        geometry, spans = bind(
            robocasa_batch_pack_tile_spans, "RobocasaBatchPackTileSpans",
            (tables, slot_geometry, slot_info, ranges, extents, directory, lanes),
            (torch.empty((views, geom_rows, 8), dtype=torch.float32),
             torch.empty((views, span_rows, 8), dtype=torch.int32)),
            (cap, len(slot_info[0, 0]), index_blocks, row_pitch, tiles_x, tiles, geom_rows, span_rows,
             ranges_size, views), 6,
        )
        for view, want in enumerate(packets):
            packets_used = int(want.ranges[-1, 1])
            assert int(extent[view, 0, 0]) == packets_used
            assert int(extent[view, 0, 1]) == len(jobs[view].spans)
            assert torch.equal(ranges[view, 0, :2 * tiles].cpu().view(tiles, 2), want.ranges.clamp(max=packet_cap))
            use = min(packets_used, packet_cap)
            g = geometry[view, :10 * use].cpu()
            m = spans[view, :4 * use].cpu()
            assert torch.equal(g.view(torch.int32), want.geometry[:10 * use].view(torch.int32))
            assert torch.equal(m, want.spans[:4 * use])
    return dict(exact=True, width=camera.width, height=camera.height, views=views)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher", choices=("sim", "pipesim", "aclnn"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cann-path", type=Path)
    parser.add_argument("--vendor", type=Path)
    parser.add_argument("--card", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if args.launcher == "aclnn":
        import torch_npu  # noqa: F401

        if args.card is None or args.vendor is None or args.cann_path is None:
            parser.error("ACLNN requires the physical card, vendor and CANN path")
        with monitor_card(args.card, args.output / "device_processes.jsonl", Path(".runtime/cache")) as monitor:
            torch.npu.set_device(0)
            bindings = _AclBindings(torch.device("npu:0"), args.cann_path, args.vendor)

            def bind(kernel, name, inputs, outputs, attrs, blocks):
                inputs, outputs = (tuple(t.npu() for t in tensors) for tensors in (inputs, outputs))
                op = bindings._bind(name, inputs, attrs, outputs)
                op.launch()
                return outputs

            try:
                result = check(bind)
            finally:
                bindings.close()
        result.update(card=monitor.card, samples=monitor.samples, active=monitor.worker_samples, pid=monitor.pid)
    else:
        def bind(kernel, name, inputs, outputs, attrs, blocks):
            execute = OpExec(kernel, launcher=args.launcher, blocks=blocks, seed_outputs=True,
                            out_dir=args.output / name)
            found = execute(*inputs, *outputs, *attrs)
            return (found,) if isinstance(found, torch.Tensor) else found

        result = check(bind)
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
