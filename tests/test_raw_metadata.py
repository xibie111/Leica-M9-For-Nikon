"""Regressions for exposure metadata and bounded TIFF metadata reads."""
import struct
import tracemalloc

import numpy as np
from PIL import Image
import pytest
import tifffile

from m9 import exif, frontend, gainmap, metadata, raw_input


@pytest.mark.parametrize("camera", ["main", "tele"])
def test_zero_ev_is_valid_and_continuous(camera, monkeypatch):
    monkeypatch.setattr(frontend.os, "cpu_count", lambda: 2)
    lin = np.random.default_rng(42).uniform(.01, .8, (32, 48, 3)).astype(np.float32)
    matrix = np.eye(3, dtype=np.float32)
    zero = frontend.b2y_from_raw(lin, matrix, frontend.RawInfo(ev100=0.0), camera=camera)
    near = frontend.b2y_from_raw(lin, matrix, frontend.RawInfo(ev100=1e-9), camera=camera)
    absent = frontend.b2y_from_raw(lin, matrix, frontend.RawInfo(), camera=camera)
    assert zero.lux_index == pytest.approx(474.9)
    assert near.lux_index == pytest.approx(zero.lux_index)
    assert absent.lux_index == 300.0
    np.testing.assert_allclose(zero.rgb, near.rgb, rtol=0, atol=1e-6)


@pytest.mark.parametrize("kind,names", [
    (1, ("StandardOutputSensitivity",)), (2, ("RecommendedExposureIndex",)), (3, ("ISOSpeed",)),
    (4, ("StandardOutputSensitivity", "RecommendedExposureIndex")),
    (5, ("StandardOutputSensitivity", "ISOSpeed")), (6, ("RecommendedExposureIndex", "ISOSpeed")),
    (7, ("StandardOutputSensitivity", "RecommendedExposureIndex", "ISOSpeed")),
])
def test_extended_iso_uses_declared_sensitivity(kind, names):
    tags = dict(ExposureTime=(1, 125), FNumber=(28, 10), ISOSpeedRatings=65535,
                SensitivityType=kind, **{name: 204800 for name in names})
    info = raw_input._exposure_info(tags)
    assert info.iso == 204800
    assert info.ev100 == pytest.approx(np.log2(2.8**2 * 125) - np.log2(2048))


@pytest.mark.parametrize("extra", [{}, {"ISOSpeed": 204800},
                                   {"SensitivityType": 3, "ISOSpeed": 0},
                                   {"SensitivityType": 5, "ISOSpeed": 204800, "StandardOutputSensitivity": 102400}])
def test_unresolved_high_iso_never_becomes_65535(extra):
    with pytest.raises(ValueError, match="Extended ISO"):
        metadata.iso_from_tags(dict(ISOSpeedRatings=65535, **extra))


@pytest.mark.parametrize("byteorder", ["<", ">"])
@pytest.mark.parametrize("bigtiff", [False, True])
def test_tiff_variants_keep_exposure_and_geometry(tmp_path, byteorder, bigtiff):
    path = tmp_path / "metadata.NEF"
    tifffile.imwrite(path, np.zeros((16, 24), np.uint16), byteorder=byteorder, bigtiff=bigtiff,
                     metadata=None, extratags=[
                         (271, "s", 0, "NIKON", False), (274, "H", 1, 6, False),
                         (33434, "2I", 1, (1, 125), False), (33437, "2I", 1, (28, 10), False),
                         (34855, "H", 1, 65535, False), (34864, "H", 1, 3, False),
                         (34867, "I", 1, 204800, False)])
    tags = frontend.dng_tags(str(path))
    assert tags["ImageWidth"] == 24 and tags["ImageLength"] == 16
    assert tags["Orientation"] == 6 and tags["ExposureTime"] == (1, 125)
    assert raw_input._exposure_info(tags).iso == 204800
    copied, skipped = exif._read_nef_fields(path)
    assert copied["ISOSpeedRatings"] == 204800 and not skipped


def test_nested_exif_high_iso_is_shared_by_meter_and_copy(tmp_path):
    fields = Image.Exif()
    fields[271] = "NIKON"
    fields[34665] = {33434: exif._rational((1, 125)), 33437: exif._rational((28, 10)),
                    34855: 65535, 34864: 3, 34867: 204800}
    path = tmp_path / "nested.NEF"
    Image.new("L", (1, 1)).save(path, format="TIFF", exif=fields.tobytes())
    tags = frontend.dng_tags(str(path))
    copied, skipped = exif._read_nef_fields(path)
    assert raw_input._exposure_info(tags).iso == copied["ISOSpeedRatings"] == 204800
    assert not skipped


@pytest.mark.parametrize("iso", [65534, 65535, 65536])
def test_iso_writer_reader_agree_at_sentinel_boundary(tmp_path, iso):
    path = tmp_path / "roundtrip.NEF"
    path.write_bytes(exif._payload({"ISOSpeedRatings": iso}, (1, 1))[6:])
    copied, skipped = exif._read_nef_fields(path)
    assert copied["ISOSpeedRatings"] == iso and not skipped


def _directory(entries, following=0):
    return (struct.pack("<H", len(entries))
            + b"".join(struct.pack("<HHII", *tag) for tag in entries)
            + struct.pack("<I", following))


@pytest.mark.parametrize("nested", [False, True])
def test_aliased_private_tags_never_materialize(tmp_path, nested):
    count, payload_size = 1000, 16384
    base_offset = 8 + (18 if nested else 0)
    payload_offset = base_offset + 2 + (count + 2) * 12 + 4
    # Make and Model legitimately share bytes; 1000 private values alias the
    # same 16 KB region, which previously allocated about 20 MB in a 28 KB file.
    entries = [(271, 2, 6, payload_offset), (272, 2, 6, payload_offset)]
    entries += [(60000 + i, 7, payload_size, payload_offset) for i in range(count)]
    root = _directory([(34665, 4, 1, base_offset)]) if nested else b""
    path = tmp_path / "aliased.NEF"
    path.write_bytes(b"II*\0\x08\0\0\0" + root + _directory(entries)
                     + b"NIKON\0" + b"\0" * (payload_size - 6))
    tracemalloc.start()
    try:
        tags = frontend.dng_tags(str(path))
        copied, skipped = exif._read_nef_fields(path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert tags == copied == {"Make": "NIKON", "Model": "NIKON"}
    assert not skipped and peak < 1024 * 1024


@pytest.mark.parametrize("entries", [
    [(271, 2, metadata.MAX_VALUE_BYTES + 1, 8)],
    [(271, 2, 16384, 8)] * 65,
])
def test_selected_metadata_has_individual_and_total_limits(tmp_path, entries):
    offset = 8 + 2 + len(entries) * 12 + 4
    entries = [(code, dtype, count, offset) for code, dtype, count, _ in entries]
    path = tmp_path / "oversize.NEF"
    path.write_bytes(b"II*\0\x08\0\0\0" + _directory(entries) + b"X" * 65537)
    with pytest.raises(ValueError, match="too long|total size limit"):
        frontend.dng_tags(str(path))


@pytest.mark.parametrize("kind", ["next", "subifd", "exif", "depth", "count"])
def test_directory_cycles_and_limits_are_explicit(tmp_path, kind):
    if kind == "next":
        body = _directory([], following=8)
    elif kind in ("subifd", "exif"):
        body = _directory([(330 if kind == "subifd" else 34665, 4, 1, 8)])
    elif kind == "depth":
        body = b"".join(_directory([(330, 4, 1, 8 + 18 * (i + 1))]) for i in range(10)) + _directory([])
    else:
        body = struct.pack("<H", metadata.MAX_IFD_TAGS + 1)
    path = tmp_path / "cycle.NEF"
    path.write_bytes(b"II*\0\x08\0\0\0" + body)
    with pytest.raises(ValueError, match="Cyclic|directory limit|Too many"):
        frontend.dng_tags(str(path))


@pytest.mark.parametrize("camera", ["main", "tele"])
def test_black_raw_fails_before_ae_overflow(camera):
    with np.errstate(all="raise"), pytest.raises(ValueError, match="positive luminance"):
        frontend.b2y_from_raw(np.zeros((64, 64, 3), np.float32), np.eye(3), frontend.RawInfo(), camera=camera)


def test_hdr_short_stripes_match_serial_pixels(monkeypatch):
    lin = np.random.default_rng(6).uniform(.01, .8, (32, 48, 3)).astype(np.float32)
    monkeypatch.setattr(frontend.os, "cpu_count", lambda: 2)
    fe = frontend.b2y_from_raw(lin, np.eye(3, dtype=np.float32), frontend.RawInfo(ev100=10), camera="tele")
    reference, reference_gain = gainmap.linear_frame_yuv(fe)
    monkeypatch.setattr(gainmap.os, "cpu_count", lambda: 64)
    actual, actual_gain = gainmap.linear_frame_yuv(fe)
    np.testing.assert_array_equal(actual, reference)
    assert actual_gain == reference_gain
    assert gainmap.make(fe).image.shape == (16, 24)
