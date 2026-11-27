import json

from PIL import Image
import pytest

from tools import validate_windows_portable as validation


@pytest.fixture
def matrix_results(tmp_path):
    source, portable = tmp_path / "source", tmp_path / "portable"
    for folder in (source, portable):
        folder.mkdir()
        image = folder / "result.jpg"
        Image.new("RGB", (8, 8), (30, 80, 120)).save(image)
        entries = [{"id": case_id, "input_sha256": "same-input", "seconds": 1.0,
                    "report": {"output": str(image)}, "jpeg_sha256": validation.sha(image)}
                   for case_id in sorted(validation.MATRIX_CASE_IDS)]
        validation.save(folder / "results.json", entries)
    return source, portable, tmp_path / "comparison.json"


def test_complete_matrix_matches_by_id(matrix_results):
    source, portable, output = matrix_results
    entries = json.loads((portable / "results.json").read_text())
    validation.save(portable / "results.json", entries[::-1])
    validation.compare(source, portable, output)
    summary = json.loads(output.read_text())
    assert summary["status"] == "PASS" and summary["matched_pairs"] == 8


@pytest.mark.parametrize("invalid", ["empty", "prefix", "duplicate", "unexpected"])
def test_incomplete_or_duplicate_matrix_cannot_pass(matrix_results, invalid):
    source, portable, output = matrix_results
    for folder in (source, portable):
        entries = json.loads((folder / "results.json").read_text())
        if invalid == "empty":
            entries = []
        elif invalid == "prefix":
            entries = entries[:4]
        elif invalid == "duplicate":
            entries[-1] = entries[0]
        else:
            entries[-1]["id"] = "unexpected_case"
        validation.save(folder / "results.json", entries)
    with pytest.raises(RuntimeError, match="Incomplete portable comparison"):
        validation.compare(source, portable, output)
    assert json.loads(output.read_text())["status"] == "FAIL"


def test_comparison_checks_current_jpeg_bytes(matrix_results):
    source, portable, output = matrix_results
    image = portable / "result.jpg"
    original = image.read_bytes()
    # A JPEG comment changes the bytes but leaves pixels, EXIF and ICC unchanged.
    image.write_bytes(original[:2] + b"\xff\xfe\x00\x07audit" + original[2:])
    with pytest.raises(RuntimeError, match="Portable photo differs"):
        validation.compare(source, portable, output)
    summary = json.loads(output.read_text())
    assert summary["status"] == "FAIL"
    for pair in summary["pairs"]:
        assert pair["checks"]["pixels"] and pair["checks"]["icc"] and pair["checks"]["exif"]
        assert not pair["checks"]["jpeg_bytes"] and not pair["checks"]["portable_jpeg_record"]


def test_custom_matrix_requires_all_configured_cases(matrix_results, tmp_path):
    source, portable, output = matrix_results
    config = tmp_path / "cases.json"
    entries = json.loads((source / "results.json").read_text())
    validation.save(config, [{"id": item["id"]} for item in entries[:2]])
    for folder in (source, portable):
        entries = json.loads((folder / "results.json").read_text())
        validation.save(folder / "results.json", entries[:1])
    with pytest.raises(RuntimeError, match="missing="):
        validation.compare(source, portable, output, config=config)
    validation.save(config, [{"id": entries[0]["id"]}])
    validation.compare(source, portable, output, config=config)
    summary = json.loads(output.read_text())
    assert summary["status"] == "PASS" and summary["matched_pairs"] == 1
