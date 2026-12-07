"""Shared operations for the PyTorch reference stages."""

import torch


def _expand(count):
    """Return the source segment and the local index of each expanded item."""
    source = torch.repeat_interleave(torch.arange(count.numel(), device=count.device), count)
    offset = count.cumsum(dim=0) - count
    return source, torch.arange(source.numel(), device=count.device) - offset[source]


def _fma(a, b, c):
    """Evaluate fused FP32 operations on FP32 inputs using FP64 intermediates."""
    return (a.double() * b.double() + c.double()).float()
