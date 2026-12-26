"""
check_table.py — load the CSV to check, merge existing results, filter the view, save.

Assumed input:
    record_table_plate_all_with_p_indices.csv
    (31 columns from the flat file + 23 columns added by the P picking step)

Columns added by this program (CHECK_COLS):
    manual_p_index     : P position confirmed / corrected by a person. 0-based sample
                         index of the original waveform (same convention as
                         p_pick_index_*). Empty if not set
    manual_p_offset_s  : same position in seconds from the record start (= index / fs)
    manual_p_source    : auto      … automatic pick (p_pick_offset_s) adopted as it is
                         candidate … highest-score candidate adopted (record held for
                                     review)
                         manual    … position typed in / corrected by a person
                         empty     … no P position
    cut_index          : cut position for dropping the tail (0-based sample index; the
                         samples from this one on are dropped). Used when shaking from
                         another event follows. Empty: the record is used to its end
    cut_offset_s       : same position in seconds from the record start (= index / fs)
    accept_or_reject   : 0 = accept (include in the dataset), 1 = reject,
                         empty = not checked yet
    note               : comment
    checked_at         : time when 0/1 was last pressed (local time, ISO format)
    checked_list       : mark put on a record when 0/1 is pressed in a run with --list
                         (a list of smrec_id such as reject candidates). Holds the file
                         name of that list. It means "checked in this list"; the
                         decision itself goes to accept_or_reject. Not changed when 0/1
                         is pressed without a list. Empty: not checked in a list

The output CSV has all the rows of "all columns of the input CSV + CHECK_COLS".
If the output CSV already exists, its CHECK_COLS are taken over by matching smrec_id
(resume).
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


KEY_COL = "smrec_id"

# Columns kept as strings (so that leading zeros and empty strings are preserved and
# written back exactly as in the input)
STR_COLS = [
    "filebasename",
    "site_id",
    "siteid2",
    "site_code",
    "eq_location_type_id",
    "eq_location_type_id_source",
    "mw_id",
    "vs30_id",
    "obs_organization_id",
    "obs_network_id",
    "installation_situation_id",
    "ascii_path",
    "ascii_ext",
    "jem_origin_time",
    "p_record_start_time",
    "p_theory_time",
    "p_pick_time",
    "p_theory_table",
    "p_theory_position",
    "p_status",
    "p_message",
]

# Integer columns with missing values (read as nullable Int64, because as float they
# would become 1044.0)
INT_COLS = [
    "smrec_id",
    "eq_source_id",
    "p_pick_index_ns",
    "p_pick_index_ew",
    "p_pick_index_ud",
    "p_candidate_count",
]

CHECK_COLS: dict[str, str] = {
    "manual_p_index": "Int64",
    "manual_p_offset_s": "float64",
    "manual_p_source": "string",
    "cut_index": "Int64",
    "cut_offset_s": "float64",
    "accept_or_reject": "Int64",
    "note": "string",
    "checked_at": "string",
    "checked_list": "string",
}

EQ_TYPE_NAME = {
    "1": "Crustal",
    "2": "Pacific plate, interplate",
    "3": "Pacific plate, intraslab",
    "4": "Philippine Sea plate, interplate",
    "5": "Philippine Sea plate, intraslab",
}

NETWORK_NAME = {"01": "K-NET", "02": "KiK-net"}

P_STATUS_ALL = [
    "picked",
    "review_edge",
    "review_multiple",
    "no_peak",
    "no_search_overlap",
    "error",
]


def _dtype_map(columns) -> dict:
    d = {}
    for c in columns:
        if c in STR_COLS or c in (
            "manual_p_source",
            "note",
            "checked_at",
            "checked_list",
        ):
            d[c] = "string"
        elif c in INT_COLS or c in ("manual_p_index", "cut_index", "accept_or_reject"):
            d[c] = "Int64"
    return d


def _empty_series(index, dtype: str) -> pd.Series:
    """All-missing column (NaN for float64, pd.NA for Int64 / string)."""
    fill = np.nan if dtype == "float64" else pd.NA
    return pd.Series(fill, index=index, dtype=dtype)


def read_csv_typed(path: Path, usecols=None) -> pd.DataFrame:
    """Read a CSV with fixed column types (the dtypes are decided from the header)."""
    header = pd.read_csv(path, nrows=0).columns
    cols = list(header) if usecols is None else [c for c in header if c in usecols]
    # float_precision="round_trip": the default fast parser can be off by 1 ulp in the
    # last digit, which would change the text when written back, so use the exact one
    df = pd.read_csv(
        path, usecols=cols, dtype=_dtype_map(cols), float_precision="round_trip"
    )
    for c in cols:
        if c in STR_COLS and c in df.columns:
            df[c] = df[c].fillna("")
    return df


def sec_to_index(sec: float, fs: float) -> int:
    """Seconds → 0-based sample index (rounded to the nearest sample)."""
    return int(math.floor(sec * fs + 0.5))


def index_to_sec(index: int, fs: float) -> float:
    return float(index) / float(fs)


class PathMapper:
    """
    Replace the leading part of ascii_path (e.g. to open WSL paths from Windows).
        --path-map /mnt/e=E:
    Can be given more than once; the first match is used. Unchanged if nothing matches.
    """

    def __init__(self, specs: list[str] | None):
        self.pairs: list[tuple[str, str]] = []
        for s in specs or []:
            if "=" not in s:
                raise ValueError(f"--path-map must be SRC=DST, got: {s}")
            src, dst = s.split("=", 1)
            self.pairs.append((src, dst))

    def __call__(self, p: str) -> str:
        for src, dst in self.pairs:
            if p.startswith(src):
                return dst + p[len(src) :]
        return p


def component_files(
    row: pd.Series, mapper: PathMapper | None = None
) -> dict[str, Path]:
    """
    Build the NS/EW/UD waveform file paths of one record (one row of the CSV).
        ascii_path + "." + component + ascii_ext
        e.g. .../AKT0129605231836.NS,  .../XXX.NS2
    """
    base = str(row["ascii_path"])
    if mapper is not None:
        base = mapper(base)
    ext = row["ascii_ext"]
    ext = "" if pd.isna(ext) else str(ext)
    return {c: Path(base + "." + c + ext) for c in ("NS", "EW", "UD")}


class Dataset:
    """
    df       : table of all records (all columns of the input CSV + CHECK_COLS)
    view     : positions of the rows to show (integer array for df.iloc). After
               filtering, the order is that of the CSV (if list_csv was given to
               set_view: the order of that list)
    list_name: file name of the list given to set_view (empty if none). When it is not
               empty, the meaning of "unchecked" changes (see unchecked)
    out_path : file to save to (None if not decided yet; it is then chosen in the save
               dialog of the GUI)
    """

    def __init__(self, df: pd.DataFrame, out_path: Path | None, mapper: PathMapper):
        self.df = df
        # Relative paths are made absolute against the cwd at start-up (so that the
        # field and the window title show where the file is)
        self.out_path = Path(out_path).expanduser().resolve() if out_path else None
        self.mapper = mapper
        self.view: np.ndarray = np.arange(len(df))
        self.list_name = ""

    # ------------------------------------------------------------------ load
    @classmethod
    def load(
        cls,
        in_path: str | Path,
        out_path: str | Path | None = None,
        path_maps: list[str] | None = None,
    ) -> tuple["Dataset", str]:
        """
        Read the input CSV. Returns (Dataset, log string).

        Handling of the check columns (CHECK_COLS):
          - If the input CSV already has them, they are used as they are (a previous
            result CSV was given to -i). In that case, without -o, the input file also
            becomes the output file (the work continues in the same file).
          - If -o is a different file from the input and already exists, its contents
            overwrite them (-o takes precedence).
        """
        in_path = Path(in_path)
        log = []

        df = read_csv_typed(in_path)
        if KEY_COL not in df.columns:
            raise ValueError(f"{in_path}: column '{KEY_COL}' not found")
        if df[KEY_COL].isna().any() or df[KEY_COL].duplicated().any():
            raise ValueError(f"{in_path}: '{KEY_COL}' must be unique and non-null")

        has_checks = [c for c in CHECK_COLS if c in df.columns]
        for c, dt in CHECK_COLS.items():
            if c in df.columns:
                df[c] = df[c].astype(dt)
            else:
                df[c] = _empty_series(df.index, dt)
        # The check columns always go last
        df = df[[c for c in df.columns if c not in CHECK_COLS] + list(CHECK_COLS)]

        n_checked = int(df["accept_or_reject"].notna().sum())
        log.append(
            f"input : {in_path}  ({len(df)} rows, {df.shape[1]} cols"
            + (f", check columns found: checked={n_checked}" if has_checks else "")
            + ")"
        )

        ds = cls(df, out_path, PathMapper(path_maps))
        if ds.out_path is None and has_checks:
            ds.out_path = (
                in_path.resolve()
            )  # a result CSV was given to -i: continue writing to the same file

        same_file = (
            ds.out_path is not None
            and ds.out_path.exists()
            and ds.out_path.samefile(in_path)
        )
        if ds.out_path is None:
            log.append("output: (not set; choose it with Save / Browse in the GUI)")
        elif same_file:
            log.append(f"output: {ds.out_path}  (same file as input)")
        elif ds.out_path.exists():
            log.append(ds.merge_results(ds.out_path))
        else:
            log.append(f"output: {ds.out_path}  (new file)")

        return ds, "\n".join(log)

    def reset_checks(self) -> None:
        """Clear all CHECK_COLS."""
        for c, dt in CHECK_COLS.items():
            self.df[c] = _empty_series(self.df.index, dt)

    def merge_results(self, path: str | Path) -> str:
        """
        Take in CHECK_COLS from an existing result CSV by matching smrec_id (the values
        of those rows are overwritten). From then on, that file is also the output file.
        Returns a log string.
        """
        path = Path(path).expanduser().resolve()
        prev = read_csv_typed(path, usecols=[KEY_COL, *CHECK_COLS])
        if KEY_COL not in prev.columns:
            raise ValueError(f"{path}: column '{KEY_COL}' not found")
        missing = [c for c in CHECK_COLS if c not in prev.columns]
        for c in missing:
            prev[c] = _empty_series(prev.index, CHECK_COLS[c])
        prev = prev.drop_duplicates(subset=KEY_COL, keep="last").set_index(KEY_COL)

        df = self.df
        common = df[KEY_COL].isin(prev.index)
        n_unknown = len(prev) - int(common.sum())
        vals = prev.reindex(df.loc[common, KEY_COL].to_numpy())
        for c, dt in CHECK_COLS.items():
            df.loc[common, c] = vals[c].astype(dt).to_numpy()
        self.out_path = path
        n_checked = int(df["accept_or_reject"].notna().sum())
        return (
            f"resume: {path}  ({len(prev)} rows, checked={n_checked}"
            + (f", {n_unknown} rows not in input were ignored" if n_unknown else "")
            + ")"
        )

    # ------------------------------------------------------------------ view
    def set_view(
        self,
        statuses: list[str] | None = None,
        query: str | None = None,
        unchecked_only: bool = False,
        list_csv: str | Path | None = None,
    ) -> str:
        """
        Restrict the rows to show. Returns a log string.

        list_csv: CSV with one smrec_id per row (e.g. a list of reject candidates). If
                  given, only the records listed there are shown, in the order of the
                  list (can be combined with the other filters). Either format:
                    - a header row with a smrec_id column (other columns are ignored)
                    - a single column without a header
                  While a list is given, its file name is written to checked_list of
                  the records for which 0/1 is pressed, and "unchecked" means "0/1 not
                  pressed in this list yet" (see unchecked)
        """
        self.list_name = Path(list_csv).name if list_csv is not None else ""
        mask = np.ones(len(self.df), dtype=bool)
        log = []
        if statuses:
            mask &= self.df["p_status"].isin(statuses).to_numpy()
            log.append(f"status in {statuses}")
        if query:
            sub = self.df.query(query, engine="python")
            mask &= self.df.index.isin(sub.index)
            log.append(f"query: {query}")
        if unchecked_only:
            mask &= self.unchecked(np.arange(len(self.df)))
            log.append("unchecked only")
        self.view = np.flatnonzero(mask)
        if list_csv is not None:
            # Read everything as strings and convert to numbers here (the header row is
            # detected at this point). utf-8-sig strips the BOM added by Excel
            tab = pd.read_csv(list_csv, header=None, dtype=str, encoding="utf-8-sig")
            first = [str(v).strip() for v in tab.iloc[0]]
            col = first.index(KEY_COL) if KEY_COL in first else None  # None: no header
            ids = pd.to_numeric(
                tab[0] if col is None else tab[col].iloc[1:], errors="coerce"
            )
            # Several columns without a header (e.g. a CSV written with row numbers) are
            # rejected, because the id column cannot be determined
            if (
                (col is None and tab.shape[1] > 1)
                or ids.isna().any()
                or (ids % 1 != 0).any()
            ):
                raise ValueError(
                    f"{list_csv}: need one integer {KEY_COL} per row "
                    f"(either a header row with a '{KEY_COL}' column, or a single column without a header)"
                )
            ids = ids.astype("int64").drop_duplicates().to_numpy()
            # Positions in the table (in list order); ids missing from the table give -1
            # and are dropped
            pos = pd.Index(self.df[KEY_COL].to_numpy(dtype="int64")).get_indexer(ids)
            n_unknown = int((pos < 0).sum())
            pos = pos[pos >= 0]
            self.view = pos[mask[pos]]
            log.append(
                f"list: {Path(list_csv).name} ({len(ids)} ids"
                + (f", {n_unknown} not in the table" if n_unknown else "")
                + ")"
            )
        return f"view  : {len(self.view)} / {len(self.df)} rows" + (
            f"  [{'; '.join(log)}]" if log else ""
        )

    def row(self, pos: int) -> pd.Series:
        """Return the record (row of df) at position pos in the view."""
        return self.df.iloc[int(self.view[pos])]

    def row_index(self, pos: int) -> int:
        return int(self.view[pos])

    def unchecked(self, rows: np.ndarray | None = None) -> np.ndarray:
        """
        Whether each record is "unchecked" (bool array). rows: row positions for df.iloc
        (default: the view).
            normally         : accept_or_reject is empty (0/1 not pressed yet)
            with a list given: checked_list is not the name of that list (0/1 not
                               pressed in that list yet). The candidates were already
                               judged in the first pass, so accept_or_reject cannot
                               tell them apart
        """
        rows = self.view if rows is None else rows
        if self.list_name:
            return (
                self.df["checked_list"]
                .iloc[rows]
                .ne(self.list_name)
                .fillna(True)
                .to_numpy(dtype=bool)
            )
        return self.df["accept_or_reject"].iloc[rows].isna().to_numpy()

    def is_unchecked(self, pos: int) -> bool:
        return bool(self.unchecked(self.view[[int(pos)]])[0])

    def n_unchecked(self) -> int:
        return int(self.unchecked().sum())

    def counts(self, whole: bool = False) -> tuple[int, int, int]:
        """(accept, reject, unchecked) counts in the view (all rows if whole=True)."""
        rows = np.arange(len(self.df)) if whole else self.view
        s = self.df["accept_or_reject"].iloc[rows]
        return int(s.eq(0).sum()), int(s.eq(1).sum()), int(self.unchecked(rows).sum())

    def first_unchecked(self, start: int = 0) -> int | None:
        """First unchecked position in the view at or after start (None if none)."""
        hits = np.flatnonzero(self.unchecked(self.view[start:]))
        return int(start + hits[0]) if hits.size else None

    def find_smrec(self, smrec_id: int) -> int | None:
        """Position of smrec_id in the view (None if it is not in the view)."""
        hits = np.flatnonzero(self.df[KEY_COL].iloc[self.view].to_numpy() == smrec_id)
        return int(hits[0]) if hits.size else None

    def note_flags(self) -> np.ndarray:
        """Whether each record in the view has a note (comment) (bool array).

        A note of whitespace only counts as no note.
        """
        col = self.df["note"]
        flags = col.notna().to_numpy()[
            self.view
        ]  # integer-array indexing returns a copy (the caller may modify it)
        hits = np.flatnonzero(flags)
        if hits.size:
            # String processing only on the rows that have a note (not on all rows)
            flags[hits] = (
                col.iloc[self.view[hits]].str.strip().ne("").to_numpy(dtype=bool)
            )
        return flags

    def next_with_note(self, pos: int, step: int = 1) -> int | None:
        """
        Position in the view of the next (previous if step < 0) record with a note after
        pos. Records without a note are skipped.
        The search wraps around at the ends (the last is followed by the first, and the
        first is preceded by the last).
        Returns pos itself if pos is the only record with a note, None if there is none.
        """
        hits = np.flatnonzero(self.note_flags())
        if hits.size == 0:
            return None
        if step < 0:
            k = (
                int(np.searchsorted(hits, pos, side="left")) - 1
            )  # the last one before pos (none: -1 → the last)
        else:
            k = int(
                np.searchsorted(hits, pos, side="right")
            )  # the first one after pos (none: back to the first)
        return int(hits[k % hits.size])

    # ------------------------------------------------------------------ write
    def set_check(
        self,
        pos: int,
        *,
        manual_index: int | None,
        fs: float | None,
        source: str,
        note: str,
        decision: int | None = None,
        checked_at: str | None = None,
        cut_index: int | None = None,
    ) -> None:
        """
        Write the check result to the record at position pos in the view.
        If decision is None, accept_or_reject and checked_at are not changed.
        If a decision is written while a list is given (list_name is not empty), the
        name of that list is also written to checked_list.
        """
        i = self.df.index[int(self.view[pos])]
        if manual_index is None or fs is None:
            self.df.at[i, "manual_p_index"] = pd.NA
            self.df.at[i, "manual_p_offset_s"] = np.nan
            self.df.at[i, "manual_p_source"] = pd.NA
        else:
            self.df.at[i, "manual_p_index"] = int(manual_index)
            self.df.at[i, "manual_p_offset_s"] = index_to_sec(int(manual_index), fs)
            self.df.at[i, "manual_p_source"] = source
        if cut_index is None or fs is None:
            self.df.at[i, "cut_index"] = pd.NA
            self.df.at[i, "cut_offset_s"] = np.nan
        else:
            self.df.at[i, "cut_index"] = int(cut_index)
            self.df.at[i, "cut_offset_s"] = index_to_sec(int(cut_index), fs)
        self.df.at[i, "note"] = note if note else pd.NA
        if decision is not None:
            self.df.at[i, "accept_or_reject"] = int(decision)
            self.df.at[i, "checked_at"] = checked_at
            if self.list_name:
                self.df.at[i, "checked_list"] = self.list_name

    def save(self, path: str | Path | None = None) -> Path:
        """
        Write to a temporary file and then replace the target (a crash while writing
        does not damage the existing file).
        If path is given, save there and use it as the output file from then on.
        """
        if path is not None:
            self.out_path = Path(path).expanduser().resolve()
        if self.out_path is None:
            raise ValueError("output path is not set")
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            prefix=self.out_path.stem + ".", suffix=".tmp", dir=self.out_path.parent
        )
        os.close(fd)
        try:
            self.df.to_csv(tmp, index=False, encoding="utf-8")
            os.replace(tmp, self.out_path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return self.out_path
