"""Force primitives for contact-rich assembly.

The caller states intent and a force; a primitive closes the loop at the physics rate, stops on a
physical event and reports translated quantities. Measurement lives in :mod:`wrench`, the
translation in :mod:`translation`, consequences in :mod:`guards`.
"""

from __future__ import annotations

from steward.ego.force.guards import GuardTrip, Limits
from steward.ego.force.primitives import Harness, Return
from steward.ego.force.translation import Quantity, summarize, steady
from steward.ego.force.wrench import (TaredWrench, Wrench, WrenchChannel, contact_wrench,
                                      root_body)

__all__ = ["GuardTrip", "Harness", "Limits", "Quantity", "Return", "TaredWrench", "Wrench",
           "WrenchChannel", "contact_wrench", "root_body", "steady", "summarize"]
