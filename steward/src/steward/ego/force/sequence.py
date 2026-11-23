"""Run an assembly as named steps with a precondition and an end-state check each.

The fastening stage kept failing in ways that were hard to read: a step ran when the hand was not
empty, or a base had moved under a step that assumed the old one, and the run reported only the
final numbers. A step here declares what must be true before it starts and what must be true after
it ends, so the first violation is named instead of showing up as "0 of 4 screws engaged".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class Step:
    """One action: what must hold before, what to do, and what must hold after."""

    name: str
    run: Callable[[], dict]
    ready: Callable[[], bool] = lambda: True
    done: Callable[[dict], bool] = lambda facts: True

    def execute(self) -> dict:
        """Run the step once and report its facts, or the condition that stopped it."""
        if not self.ready():
            return {'step': self.name, 'ok': False, 'stopped': 'precondition'}
        facts = self.run()
        if not self.done(facts):
            return {'step': self.name, 'ok': False, 'stopped': 'check', 'facts': facts}
        return {'step': self.name, 'ok': True, 'facts': facts}


@dataclass
class Sequence:
    """Steps run in order; the first that stops ends the sequence with that record."""

    name: str
    steps: list[Step]
    record: list[dict] = field(default_factory=list)

    def run(self) -> dict:
        """Run every step until one fails, and report the whole record."""
        for step in self.steps:
            outcome = step.execute()
            self.record.append(outcome)
            if not outcome['ok']:
                return {'sequence': self.name, 'ok': False, 'stopped_at': outcome, 'record': self.record}
        return {'sequence': self.name, 'ok': True, 'record': self.record}
