"""Decode pacing: hold a decayed (leaky-bucket) average of decode tokens/s at or below a cap.

Bursts run at full speed until the average, with time constant ``tau``, reaches ``rate``; after
that each step is delayed just enough to keep it there. The cap is the decode rate whose host
DRAM traffic the memory can sustain without thermal throttling, which halves the CPU expert path.
"""

from __future__ import annotations

import math
import time


class DecodePacer:
    def __init__(self, rate: float, tau: float, clock=time.monotonic, sleep=time.sleep) -> None:
        assert rate > 0 and tau > 0, (rate, tau)
        self.rate, self.tau = rate, tau
        self._clock, self._sleep = clock, sleep
        self.level = 0.0
        self.last = clock()
        self.slept = 0.0

    def wait(self, tokens: int) -> float:
        """Delay before a step of ``tokens`` decode tokens; returns the seconds slept."""
        now = self._clock()
        level = self.level * math.exp(-(now - self.last) / self.tau)
        add = tokens / self.tau
        waited = 0.0
        if level + add > self.rate and level > 0:
            waited = self.tau * math.log(level / max(self.rate - add, 1e-9))
            if waited > 0:
                self._sleep(waited)
                self.slept += waited
                now = self._clock()
                level = self.level * math.exp(-(now - self.last) / self.tau)
        self.level, self.last = level + add, now
        return max(waited, 0.0)


__all__ = ["DecodePacer"]
