"""Require a LibRaw runtime containing the audited RAW decoder security fixes."""
from __future__ import annotations

import rawpy


# LibRaw 0.22.1 fixes TALOS-2026-2331 / CVE-2026-21413. The dependency
# locks use rawpy 0.28.0, whose official wheels bundle LibRaw 0.22.2.
MIN_LIBRAW_VERSION = (0, 22, 1)


def require_safe_libraw() -> None:
    """Check the loaded library, not merely the Python package/build headers."""
    version = tuple(rawpy.libraw_version)
    if version < MIN_LIBRAW_VERSION:
        actual = ".".join(map(str, version))
        raise RuntimeError(
            f"LibRaw >= 0.22.1 is required for RAW decoder security fixes; loaded {actual}. "
            "Update the environment with setup_nef.ps1 or requirements-nef.txt."
        )
