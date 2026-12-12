from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import stat
import tempfile
from pathlib import Path

import numpy as np

from medgemma_ecg.manifest import MISSING_IDENTIFIER_VALUES, write_jsonl

CANONICAL_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
DISPLAY_ORDER = [
    ("I", 0.0),
    ("aVR", 2.5),
    ("V1", 5.0),
    ("V4", 7.5),
    ("II", 0.0),
    ("aVL", 2.5),
    ("V2", 5.0),
    ("V5", 7.5),
    ("III", 0.0),
    ("aVF", 2.5),
    ("V3", 5.0),
    ("V6", 7.5),
]


def normalize_lead_name(name: str) -> str:
    normalized = str(name).strip().upper()
    return {
        "AVR": "aVR",
        "AVL": "aVL",
        "AVF": "aVF",
    }.get(normalized, normalized)


def render_ecg(signal: np.ndarray, fs: float, lead_names: list[str], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if signal.ndim != 2 or signal.shape[1] != len(lead_names):
        raise ValueError("signal shape and lead names do not match")
    if signal.shape[0] == 0:
        raise ValueError("signal must contain samples")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("sampling rate must be finite and positive")
    normalized_leads = [normalize_lead_name(name) for name in lead_names]
    if len(set(normalized_leads)) != len(normalized_leads):
        raise ValueError("duplicate lead names after normalization")
    lead_index = {name: index for index, name in enumerate(normalized_leads)}
    missing = set(CANONICAL_LEADS) - set(lead_index)
    if missing:
        raise ValueError(f"missing required leads: {sorted(missing)}")
    if not np.isfinite(signal).all():
        raise ValueError("signal contains non-finite samples (NaN or infinity)")

    duration = min(10.0, signal.shape[0] / fs)
    figure = plt.figure(figsize=(14, 9), dpi=120)
    try:
        axes = figure.subplots(4, 1, sharex=True)
        figure.patch.set_facecolor("white")

        for row, axis in enumerate(axes[:3]):
            for column in range(4):
                lead, start = DISPLAY_ORDER[row * 4 + column]
                start_sample = int(start * fs)
                end_sample = min(start_sample + int(2.5 * fs), signal.shape[0])
                segment = signal[start_sample:end_sample, lead_index[lead]]
                time = np.arange(segment.size) / fs + start
                axis.plot(time, segment, color="#111111", linewidth=0.8)
                axis.text(start + 0.03, 1.25, lead, fontsize=9, weight="bold")
                if column:
                    axis.axvline(start, color="#cc7777", linewidth=0.4)

        rhythm = signal[: min(int(10 * fs), signal.shape[0]), lead_index["II"]]
        rhythm_time = np.arange(rhythm.size) / fs
        axes[3].plot(rhythm_time, rhythm, color="#111111", linewidth=0.8)
        axes[3].text(0.03, 1.25, "II rhythm", fontsize=9, weight="bold")

        for axis in axes:
            axis.set_xlim(0, max(10.0, duration))
            axis.set_ylim(-1.8, 1.8)
            axis.set_xticks(np.arange(0, 10.01, 0.2), minor=False)
            axis.set_xticks(np.arange(0, 10.01, 0.04), minor=True)
            axis.set_yticks(np.arange(-2.0, 2.01, 0.5), minor=False)
            axis.set_yticks(np.arange(-2.0, 2.01, 0.1), minor=True)
            axis.grid(which="major", color="#e7a4a4", linewidth=0.45)
            axis.grid(which="minor", color="#f5d5d5", linewidth=0.25)
            axis.tick_params(
                which="both", bottom=False, left=False, labelbottom=False, labelleft=False
            )
            for spine in axis.spines.values():
                spine.set_visible(False)

        figure.suptitle("12-lead ECG | 25 mm/s | 10 mm/mV", fontsize=10)
        figure.tight_layout(rect=(0, 0, 1, 0.98), h_pad=0.1)
        if not output.suffix:
            output = output.with_name(
                f"{output.name.rstrip('.')}.{plt.rcParams['savefig.format']}"
            )
        image_name = output.name
        output = output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        try:
            previous_mode = stat.S_IMODE(output.stat().st_mode)
        except FileNotFoundError:
            previous_mode = None
        else:
            if not os.access(output, os.W_OK):
                raise PermissionError(f"Cannot write read-only output: {output}")

        # main() reuses existing images: never publish a partial render as a cache hit.
        with tempfile.TemporaryDirectory(prefix=".medgemma-image-", dir=output.parent) as staging:
            staged = Path(staging) / image_name
            figure.savefig(staged, bbox_inches="tight", pad_inches=0.04)
            if previous_mode is not None:
                staged.chmod(previous_mode)
            os.replace(staged, output)
    finally:
        plt.close(figure)


def split_from_fold(fold: int) -> str:
    if 1 <= fold <= 8:
        return "train"
    if fold == 9:
        return "validation"
    if fold == 10:
        return "test"
    raise ValueError(f"unexpected PTB-XL strat_fold {fold}")


def statement_label_groups(scp_codes: dict, statements) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {"diagnostic": [], "rhythm": [], "form": []}
    for code in scp_codes:
        if code not in statements.index:
            continue
        # A listed SCP code is an annotation even when its optional likelihood is 0.
        # PTB-XL commonly encodes labels such as sinus rhythm as {"SR": 0.0}.
        row = statements.loc[code]
        for group in groups:
            try:
                enabled = float(row.get(group, 0)) == 1.0
            except (TypeError, ValueError):
                enabled = False
            if enabled:
                groups[group].append(str(code))
    return {group: sorted(set(codes)) for group, codes in groups.items()}


def clean_text(value) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def make_target(
    labels: list[str],
    report: str | None,
    rhythm_labels: list[str],
    form_labels: list[str],
    axis: str | None,
) -> dict:
    return {
        "rhythm": ", ".join(rhythm_labels) if rhythm_labels else None,
        "rate_bpm": None,
        "axis": clean_text(axis),
        "intervals": None,
        "findings": form_labels,
        "labels": labels,
        "impression": clean_text(report),
        "uncertainty": None,
    }


def _millivolts(record, requested_rate: int) -> np.ndarray:
    """Match the WFDB time base and lead amplitudes to the chart calibration."""
    if record.fs != requested_rate:
        raise ValueError(f"WFDB sampling rate {record.fs} does not match {requested_rate} Hz")
    units = record.units
    if units is None or len(units) != len(record.sig_name):
        raise ValueError("WFDB requires one voltage unit per lead")
    # WFDB p_signal already accounts for each channel's ADC gain and baseline.
    # Only convert the physical units, in the original channel order.
    scales = {"V": 1000.0, "mV": 1.0, "uV": 0.001, "µV": 0.001, "μV": 0.001}
    factors = []
    for index, unit in enumerate(units):
        if unit not in scales:
            raise ValueError(f"Unsupported WFDB voltage unit at channel {index}: {unit!r}")
        factors.append(scales[unit])
    return record.p_signal * np.asarray(factors)


def _positive_integer(value: object, field: str) -> int:
    # Accept integral CSV decimals but never truncate IDs or fractional folds.
    match = re.fullmatch(r"([0-9]+)(?:\.0+)?", str(value).strip())
    if not match or int(match[1]) == 0:
        raise ValueError(f"PTB-XL {field} must be a positive integer")
    return int(match[1])


def _plan_records(records, root: Path, filename_column: str) -> list[tuple]:
    """Check the entire selection before opening a waveform or replacing an image."""
    if records.empty:
        raise ValueError("PTB-XL selection is empty")
    seen = set()
    patients = {}
    waveforms = {}
    plan = []
    for _, row in records.iterrows():
        ecg_id = _positive_integer(row["ecg_id"], "ecg_id")
        if ecg_id in seen:
            raise ValueError("duplicate ecg_id in PTB-XL selection")
        seen.add(ecg_id)
        split = split_from_fold(_positive_integer(row["strat_fold"], "strat_fold"))
        patient = str(row["patient_id"]).strip()
        if patient.lower() in MISSING_IDENTIFIER_VALUES:
            raise ValueError("PTB-XL patient_id must be non-empty")
        # The database also represents numeric patient IDs as e.g. 123.0.
        numeric = re.fullmatch(r"([0-9]+)(?:\.0+)?", patient)
        key = str(int(numeric[1])) if numeric else patient
        if patients.setdefault(key, split) != split:
            raise ValueError("PTB-XL patient appears in multiple splits")
        record = str(row[filename_column])
        if record.strip().lower() in MISSING_IDENTIFIER_VALUES:
            raise ValueError(f"PTB-XL {filename_column} must be non-empty")
        resolved = (root / record).resolve()
        if waveforms.setdefault(resolved, split) != split:
            raise ValueError("PTB-XL waveform appears in multiple splits")
        plan.append((f"ptbxl-{ecg_id:05d}", patient, split, row))
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Render PTB-XL records and create manifests")
    parser.add_argument("--ptbxl-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("data/processed/ptbxl"))
    parser.add_argument("--sampling-rate", type=int, choices=(100, 500), default=100)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    import pandas as pd
    import wfdb

    database_csv = args.ptbxl_root / "ptbxl_database.csv"
    statements_csv = args.ptbxl_root / "scp_statements.csv"
    if not database_csv.is_file() or not statements_csv.is_file():
        raise SystemExit("PTB-XL metadata files were not found under --ptbxl-root")

    records = pd.read_csv(
        database_csv, dtype={"ecg_id": str, "strat_fold": str, "patient_id": str}
    )
    statements = pd.read_csv(statements_csv, index_col=0)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        records = records.iloc[: args.limit]

    split_rows: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    filename_column = "filename_lr" if args.sampling_rate == 100 else "filename_hr"

    plan = _plan_records(records, args.ptbxl_root, filename_column)
    for number, (sample_id, patient, split, row) in enumerate(plan, start=1):
        record_rel = str(row[filename_column])
        record_path = args.ptbxl_root / record_rel
        # ECG IDs are only unique within a dataset. Bind cached pixels to the
        # resolved source location without exposing local paths in image names.
        source_key = hashlib.sha256(str(record_path.resolve()).encode("utf-8")).hexdigest()
        # The same ECG has separate low- and high-resolution source waveforms.
        output_image = (
            args.output_root / "images" / f"{args.sampling_rate}hz"
            # Earlier renders assumed every lead was already expressed in mV.
            / split / f"{sample_id}-mv-{source_key}.png"
        )
        if args.overwrite or not output_image.is_file():
            record = wfdb.rdrecord(str(record_path))
            signal = _millivolts(record, args.sampling_rate)
            render_ecg(signal, float(record.fs), list(record.sig_name), output_image)

        codes = ast.literal_eval(str(row["scp_codes"]))
        label_groups = statement_label_groups(codes, statements)
        labels = sorted({code for values in label_groups.values() for code in values})
        try:
            image_value = str(output_image.relative_to(Path.cwd()))
        except ValueError:
            image_value = str(output_image.resolve())
        split_rows[split].append(
            {
                "id": sample_id,
                "patient_id": patient,
                "split": split,
                "image": image_value,
                "labels": labels,
                "target": make_target(
                    labels,
                    row.get("report"),
                    label_groups["rhythm"],
                    label_groups["form"],
                    row.get("heart_axis"),
                ),
                "source": "PTB-XL",
                "record": record_rel,
                "sampling_rate": args.sampling_rate,
            }
        )
        if number % 500 == 0:
            print(f"Prepared {number}/{len(records)} records", flush=True)

    for split, rows in split_rows.items():
        write_jsonl(args.output_root / f"{split}.jsonl", rows)
    print(json.dumps({split: len(rows) for split, rows in split_rows.items()}, indent=2))


if __name__ == "__main__":
    main()
