"""
2026-08-28

Read K-NET ASCII format
This script is the newest version.
"""

import re
from pathlib import Path
from typing import Any

import numpy as np


def read_ascii(
    file_path: Path | str,
    header_line_count: int = 17,
    label_width: int = 18,
):
    """
    Read a K-NET format file.

    Args:
        file_path (Path): Path to the K-NET format file.
    """

    # Read header part
    file_path = Path(file_path)

    text = file_path.read_text(encoding="ascii")
    lines = text.splitlines()
    if len(lines) < header_line_count + 1:
        raise ValueError(
            f"K-NET ASCII file is too short: {len(lines)} lines. "
            f"Expected at least {header_line_count} header lines and waveform data."
        )

    expected_labels = [
        "Origin Time",
        "Lat.",
        "Lon.",
        "Depth. (km)",
        "Mag.",
        "Station Code",
        "Station Lat.",
        "Station Lon.",
        "Station Height(m)",
        "Record Time",
        "Sampling Freq(Hz)",
        "Duration Time(s)",
        "Dir.",
        "Scale Factor",
        "Max Acc. (gal)",
        "Last Correction",
        "Memo.",
    ]

    numeric_labels = [
        "Lat.",
        "Lon.",
        "Depth. (km)",
        "Mag.",
        "Station Lat.",
        "Station Lon.",
        "Station Height(m)",
        "Duration Time(s)",
        "Max Acc. (gal)",
    ]

    label_aliases = {
        "Long.": "Lon.",
        "Station Long.": "Station Lon.",
        "Max. Acc. (gal)": "Max Acc. (gal)",
    }

    header_info: dict[str, Any] = {}

    for line in lines[:header_line_count]:
        label = line[:label_width].strip()
        value = line[label_width:].strip() if len(line) > label_width else ""

        if not label:
            raise ValueError("empty header label")

        # Alias
        label = label_aliases.get(label, label)

        if label not in expected_labels:
            raise ValueError(f"Unexpected header label: {label!r}")

        header_info[label] = value

    # Check the label
    missing_labels = [label for label in expected_labels if label not in header_info]
    if missing_labels:
        raise ValueError(f"missing K-NET ASCII header labels: {missing_labels}")

    # Convert data type
    for key in numeric_labels:
        val = header_info.get(key, "").strip()

        if val in {"", "-", "--", "---", "NA", "NaN"}:
            header_info[key] = None
            continue
        try:
            header_info[key] = float(val)
        except ValueError as exc:
            raise ValueError(f"invalid numeric header value: {key}={val!r}") from exc

    # Get sampling frequency value
    sfre = header_info.get("Sampling Freq(Hz)", "")
    sfre = re.fullmatch(
        r"\s*([+-]?\d+(?:\.\d+)?)\s*(?:Hz)?\s*",
        sfre,
    )

    if sfre is None:
        raise ValueError(
            f"invalid Sampling Freq(Hz): {header_info.get('Sampling Freq(Hz)', '')}"
        )
    header_info["Sampling Freq(Hz)"] = float(sfre.group(1))

    # Get scale factor
    scale_text = header_info.get("Scale Factor", "")
    scale_match = re.fullmatch(
        r"\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*\(([^)]*)\)\s*/\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*",
        scale_text,
    )
    if scale_match is None:
        raise ValueError(f"invalid Scale Factor: {scale_text!r}")
    nume_s = scale_match.group(1)
    unit = scale_match.group(2)
    deno_s = scale_match.group(3)

    nume = int(nume_s) if re.fullmatch(r"[+-]?\d+", nume_s) else float(nume_s)
    deno = int(deno_s) if re.fullmatch(r"[+-]?\d+", deno_s) else float(deno_s)

    header_info["unit"] = unit

    # Get the waveform data
    wave: list[str] = []
    for line in lines[header_line_count:]:
        tmp = line.strip()

        if tmp:
            wave.extend(tmp.split())

    if not wave:
        raise ValueError("waveform data are empty")

    try:
        raw_wave = np.asarray([int(w) for w in wave], dtype=np.int64)
    except ValueError as exc:
        raise ValueError("waveform data contain a non-integer value") from exc

    # Check the value
    if np.any(np.abs(raw_wave) > 9_999_999):
        raise ValueError("Wave data is out of K-NET signed 7-digit range")

    out = raw_wave * nume / deno
    out = out - np.mean(out)

    return out, header_info
