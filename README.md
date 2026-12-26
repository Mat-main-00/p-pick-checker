# P-pick checker

A desktop GUI (PySide6 + pyqtgraph) for checking automatic P-wave picks on strong-motion records by eye. For each record it shows the three-component waveform together with the automatic pick and the theoretical arrival times, lets you **confirm or correct the P position**, and stores an **accept / reject** flag (whether the record goes into the dataset or not).

- **Input**: a CSV with one row per record (theoretical travel times and the result of an automatic picker), plus the waveform files in K-NET ASCII format (NS / EW / UD)[1].
- **Operation**: compare the automatic pick and the theoretical arrivals with the waveform, fix the P position if needed, then press `0` (accept) or `1` (reject).
- **Output**: the input CSV with nine check columns appended (`manual_p_index`, `accept_or_reject`, ...).

> **Status: research code, shared as-is.** I wrote this for one specific job: quality control of about 190,000 K-NET / KiK-net records for a ground-motion dataset. The input format is therefore fixed to my own table layout, and the tool is not meant to be general. It may still be a useful starting point if you are doing something similar. No support is promised.

![Screenshot](sample/image.png)

(The bundled sample: a synthetic sine wave with a dummy pick at its onset. It is not a real record.)

## Setup

### Requirements

- [uv](https://docs.astral.sh/uv/). uv installs Python (3.13 or later) and the dependencies (PySide6, pyqtgraph, pandas, NumPy, SciPy, Matplotlib).
- An environment that can open a window. I develop and use the tool on WSL2 (Ubuntu) + WSLg. It has not been tested on native Windows or macOS.

### Steps

```bash
# 1. Get the repository
git clone <URL of this repository>
cd <repository name>

# 2. Create the environment (Python and the dependencies go into .venv)
uv sync

# 3. Check that it works
uv run python app.py -i sample/sample_input.csv
```

- The last command opens the window with the bundled sample: a synthetic sine wave that starts at 10 s, with a dummy pick at the same time. Everything else in the sample CSV is empty, so the panels on the right mostly show `-`. Press `Esc` to quit. To use your own waveforms, see [Input](#input).

## Input

### Input CSV

- One row per record (the three components share one row). The first row is the header. Comma-separated, UTF-8.
- [`sample/sample_input.csv`](sample/sample_input.csv) is a one-row sample. Its header lists exactly the columns the checker expects, so use it as the template for your own table. Only the values needed to show the record are filled in (`smrec_id`, `ascii_path`, `p_status`, `p_pick_offset_s`); everything else is empty. Additional columns are allowed and are carried over to the output CSV unchanged.

### Waveform files

- For each record three files are read: `<ascii_path>.NS<ascii_ext>`, `<ascii_path>.EW<ascii_ext>` and `<ascii_path>.UD<ascii_ext>`.
    - K-NET (`ascii_ext` empty): `<name>.NS`, `<name>.EW`, `<name>.UD`
    - KiK-net surface (`ascii_ext` = `2`): `<name>.NS2`, `<name>.EW2`, `<name>.UD2`
- The format is the K-NET / KiK-net ASCII format.
- If some components are missing, the available ones are shown (`No data` for the missing ones). If no component can be read, the record is shown as `Failed to load record` and can only be rejected. The reason is shown under `Missing` in the "Site info" panel.
- No recorded waveforms are included in this repository. `sample/sine.NS`, `.EW` and `.UD` are a synthetic sine wave written in the same format. The sample CSV refers to them by a relative path (`sample/sine`), so run the sample from the top directory of the repository.
- For your own data, either make `ascii_path` in the CSV point to your files, or replace its leading part at start-up with `--path-map`.

```bash
# Example: read /path/in/csv in the CSV as /data/knet/ascii on this machine
uv run python app.py -i <input.csv> --path-map /path/in/csv=/data/knet/ascii
```

## Running

Run from the top directory of the repository.

```bash
# Choose the save target in the GUI
uv run python app.py -i <input.csv>

# Give the save target in advance (if the file exists, work resumes from it)
uv run python app.py -i <input.csv> -o <checked.csv>

# Open a previously saved result CSV and continue (it also becomes the save target)
uv run python app.py -i <checked.csv>

# Only records held for review / only Mw >= 7.4 / only records not checked yet
uv run python app.py -i <input.csv> --status review_edge,review_multiple
uv run python app.py -i <input.csv> --query "mw >= 7.4"
uv run python app.py -i <input.csv> --unchecked-only

# Save automatically every 20 decisions, and start from smrec_id 12345
uv run python app.py -i <input.csv> -o <checked.csv> --autosave 20 --start 12345

# Replace the leading part of ascii_path (e.g. a CSV written with WSL paths, read from Windows)
uv run python app.py -i <input.csv> --path-map /mnt/e=E:

# Go through a list of reject candidates only (one smrec_id per row; see below)
uv run python app.py -i <checked.csv> --list <candidates.csv>
```

| Option                            | Meaning                                                                                                                                                                                                                                                                                                                                                                                                        |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `-i`                              | Input CSV (required). A previously saved result CSV can also be given; its check columns are loaded as they are                                                                                                                                                                                                                                                                                                |
| `-o`                              | CSV to save to (optional; it can also be chosen in the GUI with Browse… or by typing the path). If the file exists, its check columns are taken over by `smrec_id` and work resumes (they take precedence over check columns in the `-i` file). It may be the same file as `-i` (see [Output CSV](#output-csv)). If the `-i` file has check columns and `-o` is omitted, the `-i` file becomes the save target |
| `--status A,B`                    | Show only records with these `p_status` values (picked, review_edge, review_multiple, no_peak, no_search_overlap, error)                                                                                                                                                                                                                                                                                       |
| `--query "<expr>"`                | Filter the rows with a pandas query expression (e.g. `"mw >= 7.0 and obs_network_id == '01'"`)                                                                                                                                                                                                                                                                                                                 |
| `--unchecked-only`                | Show only records whose `accept_or_reject` is empty (with `--list`: only the candidates not yet checked in that list)                                                                                                                                                                                                                                                                                          |
| `--list CSV`                      | CSV with one `smrec_id` per row (e.g. reject candidates). Only these records are shown, in the order of the list (see [Reviewing a list of reject candidates](#reviewing-a-list-of-reject-candidates))                                                                                                                                                                                                         |
| `--path-map SRC=DST`              | Replace the leading part of `ascii_path` (can be given more than once)                                                                                                                                                                                                                                                                                                                                         |
| `--start SMREC_ID`                | Where to start (default: the first record not checked yet)                                                                                                                                                                                                                                                                                                                                                     |
| `--autosave N`                    | Save automatically every N decisions (0 disables it; it only works once a save target has been set)                                                                                                                                                                                                                                                                                                            |
| `--zoom-window SEC`               | Time span used by the `Z` key (default 4 s)                                                                                                                                                                                                                                                                                                                                                                    |
| `--font-size PT`                  | Font size (default 20)                                                                                                                                                                                                                                                                                                                                                                                         |
| `--hide-theory` / `--hide-ranges` | Start with the theoretical P/S lines / the search-range and input-window bands hidden (toggle with `T` / `U`)                                                                                                                                                                                                                                                                                                  |

Filters only restrict which rows are **shown**. The saved CSV always contains all rows.

## Typical workflow

1. Start with `-o` to set the save target. The first record that has not been checked yet is shown.
2. The dashed purple line (manual) is the P position. If it is off, double-click on the waveform, press `X` and type the time in seconds, or move it with `←` / `→`. `Z` zooms in around the P position and `R` goes back to the full view.
3. Records without an adopted automatic pick (held for review, etc.) have no manual line. If the candidate (dotted orange line) is right, adopt it with `C`; otherwise place the P position by double-clicking, etc.
4. If shaking from another earthquake follows in the same record, Shift+double-click at the end of the part you want to keep (or press `V` and type the time) to place a cut position.
5. Press `0` (accept) or `1` (reject). The decision is recorded together with the P position, the cut position and the comment, and the next record is shown. Accepting requires a P position.
6. `Ctrl+S` saves and `Esc` quits. Next time, give the same `-o` (or give the result CSV to `-i`) to continue where you stopped.

### Choosing where to save (Check panel)

- Type a path in the **Output CSV** field, or choose a file with **Browse…**
- **Save CSV (Ctrl+S)**: saves to the save target if one is set; otherwise a file dialog opens
- **Ctrl+Shift+S**: always opens the dialog and saves under the chosen name
- **Open results… (Ctrl+O)**: opens an existing result CSV and takes over its accept/reject flags and P positions. That file also becomes the save target (if there are unsaved changes, you are asked before they are replaced)
- The number of unsaved decisions is shown as `*` in the title bar and in the Check panel
- The upper right of the Check panel shows the current position / number of records, the number not checked yet, the numbers of accepted and rejected records and the accept rate (while a filter is active, the numbers over all rows are shown as well), and the number of records with a comment

### Initial P position

| State of the record                                                | Manual line shown                  |
| ------------------------------------------------------------------ | ---------------------------------- |
| The output CSV has `manual_p_index`                                | That position                      |
| Not checked yet and `p_status == picked`                           | The automatic pick (source = auto) |
| Otherwise (held for review, no pick, or already checked without P) | None (no line is drawn)            |

### Band-pass display

- The `E` key, or the **Band-pass (E)** check box below the waveforms, switches between the raw waveform and the band-pass filtered waveform. The default cut-off frequencies are 0.1–20 Hz.
- The cut-off frequencies are changed in the two fields next to the check box (low – high, Hz). They are applied when you press Enter or move the focus out of the field.
- The filter is a 4th-order Butterworth filter applied forward and backward (zero phase, `scipy.signal.sosfiltfilt`).
- While it is on, the title of each plot reads like `NS (band-pass 0.1–20 Hz)`. It stays on when you move to another record.
- **Only the displayed waveform changes.** The sample indices of the P and cut positions, the FAS, and the saved CSV all refer to the raw waveform.
- If the cut-off frequencies are invalid (not a number, low ≥ high, or high at or above the Nyquist frequency), the raw waveform is shown and the reason appears in red in the plot title and next to the fields.

### Reviewing a list of reject candidates

After the first pass, you may flag records as reject candidates by some mechanical criterion (for example, a signal-to-noise ratio measured around the P position) and then want to look at each of them before actually rejecting it. Write the `smrec_id`s of the candidates to a CSV and pass it with `--list`.

```bash
uv run python app.py -i <checked.csv> --list <candidates.csv>
```

- The list CSV has one `smrec_id` per row, with or without a header. If there is a column named `smrec_id`, that column is read; otherwise the first column. Other columns (the SNR, etc.) are ignored.
- Only the records in the list are shown, **in the order of the list**. `0` / `1` sets the decision again and moves on to **the next record in the list**, not to the neighboring row of the table. `F` / `B` / `N` / `M` / `G` also stay inside the list.
- The decision and P position from the first pass are shown, so press `0` to keep the record or `1` to reject it. The final decision is still stored in `accept_or_reject`, and `checked_at` is updated. Records outside the list are not changed, and the saved CSV still contains all rows.
- Pressing `0` / `1` also writes the file name of the list into the `checked_list` column. In a `--list` session, "not checked yet" means "in the list and not yet marked with the name of this list". The next start with the same list therefore begins at the first unmarked candidate, `N` jumps to the next unmarked candidate, and `--unchecked-only` shows only the unmarked ones.
- Lists are identified by **file name**, not by path. A regenerated list with the same file name continues where you stopped; a list with a different file name starts with every candidate unchecked.
- The Check panel shows the position within the list (`list 37 / 1234`), how many candidates are still unchecked, and whether the record on screen has been checked in this list. The title bar shows `[list: <file name>]`.
- Duplicate IDs in the list are used once, and IDs that are not in the table are ignored (the start-up log reports how many).
- Together with `--status` / `--query` / `--unchecked-only`, only records that satisfy all the conditions are shown.

## Key bindings

The keys are disabled while the cursor is in the comment box or in an input field; leave the field with `Esc` or `Enter`.

| Key                | Action                                                                                                                                                                                                                                               |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `0` / `1`          | Accept / reject and go to the next record (the P position, cut position and comment are stored at the same time). A record without a P position, or one that could not be read, cannot be accepted and a warning is shown (it can still be rejected) |
| `F` / `B`          | Next / previous record (the decision is not changed; changes to the P position or comment are kept)                                                                                                                                                  |
| `N`                | Go to the next record that has not been checked yet                                                                                                                                                                                                  |
| `M` / `Shift+M`    | Go to the next / previous record that has a comment (wraps around at the ends)                                                                                                                                                                       |
| `G`                | Go to a given `smrec_id` (or `#120` for the 120th record in the current view)                                                                                                                                                                        |
| `X`                | Move to the P position field. The line follows the value. `Enter` / `Esc` to go back                                                                                                                                                                 |
| `V`                | Move to the cut-off time field (same as above)                                                                                                                                                                                                       |
| `I`                | Move to the comment box (highlighted while you type). `Enter` / `Esc` to go back; a comment is a single line, so `Enter` does not insert a line break                                                                                                |
| Shift+double-click | Set the cut position to the clicked time                                                                                                                                                                                                             |
| `Shift+D`          | Remove the cut position (use the record to its end)                                                                                                                                                                                                  |
| `←` / `→`          | Move the P position by 1 sample (`Shift`: 10 samples, `Ctrl`: 100 samples)                                                                                                                                                                           |
| Double-click       | Set the P position to the clicked time                                                                                                                                                                                                               |
| `C`                | Adopt the automatic pick (for records held for review: the candidate with the highest score) as the P position                                                                                                                                       |
| `D` / `Delete`     | Remove the P position (saved as "no P")                                                                                                                                                                                                              |
| `Z`                | Zoom to `--zoom-window` seconds around the P position                                                                                                                                                                                                |
| `A` / `S`          | Zoom in / out by a factor of 2 around the P position (around the center of the view if there is no P position)                                                                                                                                       |
| `Q` / `W`          | Zoom in / out by a factor of 2 around the center of the view                                                                                                                                                                                         |
| `Y`                | Rescale the amplitude axis to the time range currently shown                                                                                                                                                                                         |
| `E`                | Switch between the raw and the band-pass filtered waveform                                                                                                                                                                                           |
| `T` / `U`          | Show or hide the theoretical P/S lines / the search-range and input-window bands                                                                                                                                                                     |
| `R`                | Reset the view                                                                                                                                                                                                                                       |
| `Ctrl+S`           | Save the CSV (a dialog opens if no save target is set)                                                                                                                                                                                               |
| `Ctrl+Shift+S`     | Choose the save target in a dialog and save (same as Browse…)                                                                                                                                                                                        |
| `Ctrl+O`           | Open an existing result CSV and continue from it (same as Open results…)                                                                                                                                                                             |
| `H` / `F1`         | Help                                                                                                                                                                                                                                                 |
| `Esc`              | Quit (if there are unsaved changes, you are asked whether to save)                                                                                                                                                                                   |

Zooming and panning with the mouse wheel and by dragging work as usual in pyqtgraph.

## Output CSV

The following nine columns are appended after all the columns (and all the rows) of the input CSV.

| Column              | Type                   | Meaning                                                                                                                                                                          |
| ------------------- | ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `manual_p_index`    | integer (may be empty) | P position after checking. 0-based sample number of the original waveform (same convention as `p_pick_index_*`)                                                                  |
| `manual_p_offset_s` | float                  | The same position in seconds from the first sample (= index / fs)                                                                                                                |
| `manual_p_source`   | string                 | `auto` (the automatic pick adopted as it is) / `candidate` (a candidate adopted) / `manual` (typed or moved by a person) / empty (no P)                                          |
| `cut_index`         | integer (may be empty) | Cut position. 0-based sample number of the original waveform; **the samples from this one on are discarded** (use `wave[:cut_index]`). Empty means the record is used to its end |
| `cut_offset_s`      | float                  | The same position in seconds from the first sample (= index / fs)                                                                                                                |
| `accept_or_reject`  | integer (may be empty) | 0 = accept (include in the dataset), 1 = reject, empty = not checked yet                                                                                                         |
| `note`              | string                 | Comment                                                                                                                                                                          |
| `checked_at`        | string                 | Time when `0` / `1` was last pressed                                                                                                                                             |
| `checked_list`      | string                 | File name of the `--list` file under which `0` / `1` was last pressed; empty for records never judged in a list review                                                           |

- The input columns are written back unchanged: leading zeros in `obs_network_id`, empty `ascii_ext`, integer `p_pick_index_*` and so on keep the representation they had in the input.
- Seconds are converted to a sample number with `floor(sec * fs + 0.5)`, where `fs` is the sampling frequency in the waveform header (a warning is shown in the panel if it differs from `p_native_fs_hz`).
- Saving writes a temporary file and then replaces the target, so a crash in the middle of saving does not damage the previous CSV.
- The save target may be the same file as `-i` (the input columns stay as they are, the check columns are appended, and the same command continues the work next time). However, if you rerun the picking step and regenerate the input CSV, the manual results are lost with it, so a separate file (`..._checked.csv` or similar) is safer.
- With my table of about 190,000 rows, loading takes about 2 s and saving about 5 s. Every save rewrites all rows.

## License

This code is licensed under the MIT License.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

The dependencies are installed separately and remain under their own licenses (PySide6 / Qt: LGPL-3.0 or GPL for the community edition; pyqtgraph: MIT; pandas, NumPy and SciPy: BSD-3-Clause; Matplotlib: Matplotlib license).

This software is provided as-is, without warranty of any kind. It is not an officially supported product or service of the author's institution.

## References

[1] National Research Institute for Earth Science and Disaster Resilience (2019). NIED K-NET, KiK-net, National Research Institute for Earth Science and Disaster Resilience, doi: 10.17598/NIED.0004.

## Author

Yuma Matsumoto
