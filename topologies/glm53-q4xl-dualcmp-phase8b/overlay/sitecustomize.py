"""Standalone Phase 5 MTP speculative decoding hook for GLM-5.3 UD-Q4_K_XL.

Prepended on PYTHONPATH ahead of FreeToken's `python/` source tree so `freetoken_mtpspec`
installs cleanly when `FREETOKEN_GLM_MTP_SPEC` or `FREETOKEN_GLM_MTP_SPEC_ALWAYS_ON=1` is set.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent

if os.environ.get("FREETOKEN_GLM_MTP_SPEC") or os.environ.get("FREETOKEN_GLM_MTP_SPEC_ALWAYS_ON") == "1":
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    import freetoken_mtpspec

    freetoken_mtpspec.install()
