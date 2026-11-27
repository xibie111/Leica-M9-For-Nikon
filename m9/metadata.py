"""Read the small TIFF/EXIF subset used by M9 without loading image/private data."""
from __future__ import annotations

from numbers import Integral
import os
import struct


ISO_FIELDS = {34855: "ISOSpeedRatings", 34864: "SensitivityType",
              34865: "StandardOutputSensitivity", 34866: "RecommendedExposureIndex",
              34867: "ISOSpeed"}
_SENSITIVITIES = {
    1: ("StandardOutputSensitivity",), 2: ("RecommendedExposureIndex",), 3: ("ISOSpeed",),
    4: ("StandardOutputSensitivity", "RecommendedExposureIndex"),
    5: ("StandardOutputSensitivity", "ISOSpeed"),
    6: ("RecommendedExposureIndex", "ISOSpeed"),
    7: ("StandardOutputSensitivity", "RecommendedExposureIndex", "ISOSpeed"),
}
_FORMATS = {1: "B", 2: "s", 3: "H", 4: "I", 5: "II", 6: "b", 7: "B", 8: "h",
            9: "i", 10: "ii", 11: "f", 12: "d", 13: "I", 16: "Q", 17: "q", 18: "Q"}
MAX_VALUE_BYTES = 64 * 1024
MAX_METADATA_BYTES = 1024 * 1024
MAX_IFDS, MAX_IFD_TAGS, MAX_DEPTH = 128, 4096, 8


def iso_from_tags(tags: dict) -> int:
    """Resolve Exif's 65535 sentinel using the declared ISO 12232 sensitivity."""
    value = tags.get("ISOSpeedRatings", tags.get("PhotographicSensitivity", 0))
    if not isinstance(value, Integral) or isinstance(value, bool) or not 0 <= value < 2**32:
        raise ValueError("Invalid photographic sensitivity")
    if value != 65535:
        return int(value)
    # CIPA Exif: types 4..7 declare equal values for the listed parameters.
    sensitivity = tags.get("SensitivityType")
    names = _SENSITIVITIES.get(sensitivity, ()) if isinstance(sensitivity, Integral) and not isinstance(sensitivity, bool) else ()
    values = [tags[name] for name in names if name in tags]
    if (not values or any(not isinstance(v, Integral) or isinstance(v, bool)
                          or not 65535 <= v < 2**32 for v in values)
            or len(set(values)) != 1):
        raise ValueError("Extended ISO requires consistent sensitivity metadata")
    return int(values[0])


def read_tiff_ifds(path, fields: dict[int, str], *, subifds=True, skip_invalid=False):
    """Return image IFDs and skipped fields; Exif is nested under ``ExifTag``.

    Only allowlisted values and directory pointers are read. In particular, this
    does not instantiate TiffPage, which eagerly loads some private TIFF tags.
    Classic TIFF and BigTIFF, either byte order, use the same bounded traversal.
    """
    pages, skipped, cache, active = [], {}, {}, set()
    used = 0
    with open(path, "rb") as stream:
        size = os.fstat(stream.fileno()).st_size

        def read_at(offset, count):
            if offset < 0 or count < 0 or offset + count > size:
                raise ValueError("TIFF metadata points outside the file")
            stream.seek(offset)
            result = stream.read(count)
            if len(result) != count:
                raise ValueError("Truncated TIFF metadata")
            return result

        header = read_at(0, 8)
        order = {b"II": "<", b"MM": ">"}.get(header[:2])
        if order is None:
            raise ValueError("Invalid TIFF byte order")
        version = struct.unpack(order + "H", header[2:4])[0]
        if version == 42:
            offset_size, count_size, entry_size = 4, 2, 12
            offset_fmt, count_fmt, entry_fmt = "I", "H", "HHI4s"
            first = struct.unpack(order + "I", header[4:8])[0]
        elif version == 43 and header[4:8] == struct.pack(order + "HH", 8, 0):
            offset_size, count_size, entry_size = 8, 8, 20
            offset_fmt, count_fmt, entry_fmt = "Q", "Q", "HHQ8s"
            first = struct.unpack(order + "Q", read_at(8, 8))[0]
        else:
            raise ValueError("Unsupported TIFF header")

        def value_of(dtype, count, data, code):
            nonlocal used
            fmt = _FORMATS.get(dtype)
            if fmt is None:
                raise ValueError("Unsupported TIFF metadata type")
            length = count * struct.calcsize(order + fmt)
            if length > MAX_VALUE_BYTES:
                raise ValueError("TIFF metadata value is too long")
            used += length
            if used > MAX_METADATA_BYTES:
                raise ValueError("TIFF metadata exceeds its total size limit")
            if length > offset_size:
                data = read_at(struct.unpack(order + offset_fmt, data)[0], length)
            else:
                data = data[:length]
            if dtype == 2:
                return data.rstrip(b"\0").decode("utf-8", errors="replace").strip()
            if dtype == 7 or (dtype == 1 and count != 1):
                return data
            values = struct.unpack(order + str(count * len(fmt)) + fmt[-1], data)
            return values[0] if len(values) == 1 and code != 273 else values

        def visit(offset, depth=0, *, exif=False):
            if offset in active:
                raise ValueError("Cyclic TIFF metadata directories")
            if offset in cache:
                return cache[offset]
            if depth > MAX_DEPTH or len(cache) >= MAX_IFDS:
                raise ValueError("TIFF metadata directory limit exceeded")
            if offset < 8:
                raise ValueError("Invalid TIFF metadata directory offset")
            active.add(offset)
            count = struct.unpack(order + count_fmt, read_at(offset, count_size))[0]
            if count > MAX_IFD_TAGS:
                raise ValueError("Too many TIFF metadata tags")
            entries = read_at(offset + count_size, count * entry_size + offset_size)
            tags, pointers = {}, {}
            cache[offset] = tags
            if not exif:
                pages.append(tags)
            for i in range(count):
                code, dtype, number, data = struct.unpack_from(order + entry_fmt, entries, i * entry_size)
                if code not in fields and code not in (34665, 330):
                    continue
                if code == 330 and (not subifds or exif):
                    continue
                name = fields.get(code, "ExifIFD" if code == 34665 else "SubIFDs")
                try:
                    if code in (34665, 330):
                        if dtype not in (4, 13, 16, 18) or not 0 < number <= MAX_IFDS or (code == 34665 and number != 1):
                            raise ValueError("Invalid TIFF metadata directory pointer")
                        pointers[code] = value_of(dtype, number, data, code)
                    else:
                        tags[name] = value_of(dtype, number, data, code)
                except (ValueError, struct.error) as error:
                    if not skip_invalid:
                        raise
                    skipped[name] = str(error)
            if 34665 in pointers:
                try:
                    tags["ExifTag"] = visit(pointers[34665], depth + 1, exif=True)
                except (ValueError, struct.error) as error:
                    if not skip_invalid:
                        raise
                    skipped["ExifIFD"] = str(error)
            if 330 in pointers:
                offsets = pointers[330]
                for child in offsets if isinstance(offsets, tuple) else (offsets,):
                    visit(child, depth + 1)
            if subifds and not exif:
                following = struct.unpack_from(order + offset_fmt, entries, count * entry_size)[0]
                if following:
                    visit(following, depth)
            active.remove(offset)
            return tags

        if not first:
            raise ValueError("RAW file contains no TIFF image directories")
        visit(first)
    return pages, skipped
