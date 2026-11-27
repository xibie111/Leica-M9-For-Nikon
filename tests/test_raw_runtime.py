"""An old dynamically loaded LibRaw must fail before processing RAW input."""
import pytest

from m9 import raw_runtime


@pytest.mark.parametrize("version", [(0, 21, 4), (0, 22, 0)])
def test_rejects_vulnerable_loaded_libraw_even_with_new_headers(monkeypatch, version):
    monkeypatch.setattr(raw_runtime.rawpy, "libraw_version", version)
    monkeypatch.setattr(raw_runtime.rawpy, "libraw_version_compiled", (0, 22, 2), raising=False)
    with pytest.raises(RuntimeError, match="LibRaw >= 0.22.1"):
        raw_runtime.require_safe_libraw()


@pytest.mark.parametrize("version", [(0, 22, 1), (0, 22, 2)])
def test_accepts_fixed_loaded_libraw(monkeypatch, version):
    monkeypatch.setattr(raw_runtime.rawpy, "libraw_version", version)
    raw_runtime.require_safe_libraw()
