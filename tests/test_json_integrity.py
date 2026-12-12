import json
from pathlib import Path

import pytest

from medgemma_ecg.evaluate import main
from medgemma_ecg.infer import extract_json
from medgemma_ecg.manifest import ManifestError, load_jsonl, write_jsonl

INVALID = [
    '{"labels":["A"],"labels":[]}',
    r'{"labels":[],"\u006cabels":["B"]}',
    '{"labels":[],"intervals":{"qrs":70,"qrs":90}}',
    '{"labels":[],"value":NaN}',
    '{"labels":[],"value":-Infinity}',
    '{"labels":[],"value":Infinity}',
    '{"labels":[],"value":1e999}',
]


@pytest.mark.parametrize("response", INVALID)
@pytest.mark.parametrize(
    "wrapper", ["{}", "```json\n{}\n```", "Answer: {} done", "Example: {{}}. {}"]
)
def test_invalid_objects_are_not_recovered_as_predictions(response: str, wrapper: str) -> None:
    assert extract_json(wrapper.format(response)) is None


@pytest.mark.parametrize("line", INVALID)
def test_jsonl_error_identifies_the_source_line(tmp_path: Path, line: str) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text("{}\n\n" + line + "\n", encoding="utf-8")
    with pytest.raises(ManifestError, match=r"rows\.jsonl:3: invalid JSON"):
        load_jsonl(path)


def test_duplicate_labels_cannot_turn_a_mismatch_into_a_perfect_score(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    source = tmp_path / "references.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    report = tmp_path / "report.json"
    write_jsonl(source, [{"id": "a", "patient_id": "synthetic", "labels": ["A"]}])
    predictions.write_text('{"id":"a","labels":[],"labels":["A"]}\n', encoding="utf-8")
    report.write_bytes(b"previous")
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--references",
                str(source),
                "--predictions",
                str(predictions),
                "--output",
                str(report),
                "--bootstrap-samples",
                "0",
            ]
        )
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert "duplicate" in captured.err and "predictions.jsonl:1" in captured.err
    assert not captured.out
    assert report.read_bytes() == b"previous"


def test_write_refuses_nonfinite_values_without_partial_replacement(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_bytes(b"previous")
    with pytest.raises(ValueError):
        write_jsonl(path, [{"id": "a"}, {"target": {"value": float("nan")}}])
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


def test_literals_and_repeated_keys_in_separate_objects_are_valid(tmp_path: Path) -> None:
    row = {"id": 9007199254740993, "labels": [], "parsed": {"labels": []}, "note": "NaN"}
    assert extract_json("Answer: " + json.dumps(row)) == row
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, [row])
    assert load_jsonl(path) == [{**row, "_manifest": str(path), "_line": 1}]
