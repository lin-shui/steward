"""Physics translation: raw wrench samples become a few quantities a model can reason about.

The estimator compresses hundreds of contact samples into a mean, a standard deviation and a
sample count, then attaches event flags the primitive itself observed. It deliberately contains
no task thresholds: it reports "contact load 1.02 N +/- 0.11 N" or "insertion 0.0084 m", never
"enough" or "good". Deciding that belongs to the caller.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Sensor floor only: below this the contact is numerically indistinguishable from the tared
# free-space reading. It is not a task threshold and never decides success.
CONTACT_FLOOR_N = 0.02


@dataclass(frozen=True)
class Quantity:
    """One measured physical quantity: mean, standard deviation, sample count and unit."""

    mean: float
    sigma: float
    samples: int
    unit: str

    def to_dict(self) -> dict:
        """JSON-safe form reported to the caller and written to the transcript."""
        return {"mean": round(self.mean, 6), "sigma": round(self.sigma, 6),
                "samples": self.samples, "unit": self.unit}


def summarize(values, unit: str) -> Quantity:
    """Mean and sample standard deviation of ``values``; empty input reports zero samples."""
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return Quantity(mean=0.0, sigma=0.0, samples=0, unit=unit)
    sigma = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return Quantity(mean=float(array.mean()), sigma=sigma, samples=int(array.size), unit=unit)


def steady(values, tolerance: float, minimum: int = 8) -> list[float]:
    """Longest trailing window whose peak-to-peak spread stays within ``tolerance``.

    Contact onset and impact live at the start of a press; the settled load lives at the end.
    Reporting the trailing steady window keeps the impact out of the number the caller acts on.
    """
    window = [float(value) for value in values]
    for start in range(len(window)):
        tail = window[start:]
        if len(tail) < minimum:
            return []
        if max(tail) - min(tail) <= tolerance:
            return tail
    return []


def contact_flags(loads, events=()) -> list[str]:
    """Event flags plus ``lost_contact`` when the trailing load returned to the sensor floor."""
    flags = list(events)
    if loads and float(loads[-1]) <= CONTACT_FLOOR_N and "contact" in flags:
        flags.append("lost_contact")
    return flags
