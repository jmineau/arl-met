"""Tests for concatenating ARL files into a single file."""

import importlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from arlmet import ARLFormatError, ARLFormatWarning, File, concat, concat_by_time
from arlmet.vertical import PressureAxis

from ._helpers import make_test_grid

# The module, not the function arlmet._ops re-exports under the same name.
concat_module = importlib.import_module("arlmet._ops.concat")


def write_arl(path, times, *, grid=None, vertical_axis=None, source="TEST"):
    """Write a small ARL file with PRSS+TEMP records at each given time."""
    grid = grid if grid is not None else make_test_grid()
    vertical_axis = (
        vertical_axis
        if vertical_axis is not None
        else PressureAxis(levels=[0.0, 1000.0])
    )
    base = np.arange(grid.nx * grid.ny, dtype=np.float32).reshape(grid.ny, grid.nx)

    with File(
        path, mode="w", source=source, grid=grid, vertical_axis=vertical_axis
    ) as arl:
        for i, time in enumerate(times):
            time = pd.Timestamp(time)
            rs = arl.create_recordset(time, forecast=0)
            rs.create_datarecord("PRSS", level=0, forecast=0, data=1000.0 + base + i)
            rs.create_datarecord("TEMP", level=1, forecast=0, data=280.0 + base + i)
    return path


def test_concat_joins_files_in_time_order(tmp_path):
    early = write_arl(tmp_path / "early.arl", ["2024-01-01 00:00", "2024-01-01 06:00"])
    late = write_arl(tmp_path / "late.arl", ["2024-01-01 12:00", "2024-01-01 18:00"])
    out = tmp_path / "day.arl"

    # Pass out of order; the output is in valid-time order all the same.
    concat([late, early], out)

    with File(out) as merged:
        assert merged.times == [
            pd.Timestamp("2024-01-01 00:00"),
            pd.Timestamp("2024-01-01 06:00"),
            pd.Timestamp("2024-01-01 12:00"),
            pd.Timestamp("2024-01-01 18:00"),
        ]
        assert merged.grid == make_test_grid()
        assert merged.vertical_axis.levels.tolist() == [0.0, 1000.0]


def test_concat_is_byte_level_append(tmp_path):
    a = write_arl(tmp_path / "a.arl", ["2024-01-01 00:00"])
    b = write_arl(tmp_path / "b.arl", ["2024-01-01 06:00"])
    out = tmp_path / "ab.arl"

    concat([b, a], out)

    # Inputs that do not interleave are appended whole, in time order.
    assert out.read_bytes() == a.read_bytes() + b.read_bytes()


def test_concat_refuses_a_missing_hour(tmp_path):
    # Hours 00-05 and 12-17 leave 05:00 to 12:00, where HYSPLIT stops reading (#301).
    early = write_arl(
        tmp_path / "a.arl", pd.date_range("2024-01-01 00", periods=6, freq="h")
    )
    late = write_arl(
        tmp_path / "c.arl", pd.date_range("2024-01-01 12", periods=6, freq="h")
    )
    out = tmp_path / "day.arl"

    with pytest.raises(
        ValueError,
        match=r"2024-01-01 05:00 to 2024-01-01 12:00 is 7 h.*first two are 1 h apart"
        r".*Add the missing input files",
    ):
        concat([early, late], out)

    assert not out.exists()
    assert list(tmp_path.glob("*.partial")) == []


@pytest.mark.parametrize("hours", [3, 6])
def test_concat_accepts_a_step_longer_than_an_hour(tmp_path, hours):
    # The spacing is that of the first two time steps, not an hour.
    times = pd.date_range("2024-01-01 00", periods=8, freq=f"{hours}h")
    first = write_arl(tmp_path / "a.arl", times[:4])
    second = write_arl(tmp_path / "b.arl", times[4:])
    out = tmp_path / "out.arl"

    concat([second, first], out)

    with File(out) as merged:
        assert merged.times == list(times)
        assert merged.check() == []


def _steps_on_disk(path):
    """Valid times of a file's index records in file order, repeats included."""
    with File(path) as arl:
        return [time.hour for time, _, _ in arl._steps]


def test_concat_merges_interleaved_inputs_hour_by_hour(tmp_path):
    # HYSPLIT finds a time step by its position, so 00 02 04 01 03 05 on disk
    # would read 01 as 00, 03 as 02 and 05 as 04 (#80).
    odd = write_arl(tmp_path / "odd.arl", [f"2024-01-01 {h:02d}:00" for h in (1, 3, 5)])
    even = write_arl(
        tmp_path / "even.arl", [f"2024-01-01 {h:02d}:00" for h in (0, 2, 4)]
    )
    out = tmp_path / "out.arl"

    concat([odd, even], out)

    assert _steps_on_disk(out) == [0, 1, 2, 3, 4, 5]
    with File(out) as merged, File(odd) as fo, File(even) as fe:
        assert merged.check() == []
        for src in (fo, fe):
            for time in src.times:
                np.testing.assert_array_equal(
                    merged[time][(1, "TEMP")].read(), src[time][(1, "TEMP")].read()
                )


def _repeat_step(path, dest, k):
    """Write ``path`` to ``dest`` with time step ``k`` repeated after itself."""
    raw = path.read_bytes()
    with File(path) as arl:
        _, position, n_bytes = arl._steps[k]
    step = raw[position : position + n_bytes]
    dest.write_bytes(raw[: position + n_bytes] + step + raw[position + n_bytes :])
    return dest


def test_concat_still_refuses_a_directory_dest(tmp_path):
    early = write_arl(tmp_path / "early.arl", ["2024-01-01 00:00"])
    late = write_arl(tmp_path / "late.arl", ["2024-01-01 06:00"])
    (tmp_path / "out").mkdir()

    with pytest.raises(IsADirectoryError, match="dest .*out.* is a directory"):
        concat([early, late], tmp_path / "out")


def test_concat_writes_a_repeated_time_step_once(tmp_path):
    # As about nine NOAA HRRR archive files do, 14:00 is on disk twice.
    clean = write_arl(
        tmp_path / "clean.arl", [f"2015-11-30 {h:02d}:00" for h in range(12, 18)]
    )
    repeated = _repeat_step(clean, tmp_path / "repeated.arl", 2)
    later = write_arl(
        tmp_path / "later.arl", [f"2015-11-30 {h:02d}:00" for h in range(18, 24)]
    )
    out = tmp_path / "out.arl"

    with pytest.warns(ARLFormatWarning, match="repeated"):
        concat([repeated, later], out)

    assert _steps_on_disk(out) == list(range(12, 24))
    assert out.read_bytes() == clean.read_bytes() + later.read_bytes()
    with File(out) as merged:
        assert merged.check() == []


def test_concat_preserves_record_values(tmp_path):
    a = write_arl(tmp_path / "a.arl", ["2024-01-01 00:00"])
    b = write_arl(tmp_path / "b.arl", ["2024-01-01 06:00"])
    out = tmp_path / "ab.arl"

    concat([a, b], out)

    with File(a) as fa, File(b) as fb, File(out) as merged:
        for src in (fa, fb):
            for time in src.times:
                for level, var in ((0, "PRSS"), (1, "TEMP")):
                    np.testing.assert_array_equal(
                        merged[time][(level, var)].read(),
                        src[time][(level, var)].read(),
                    )


def test_concat_returns_output_path(tmp_path):
    a = write_arl(tmp_path / "a.arl", ["2024-01-01 00:00"])
    b = write_arl(tmp_path / "b.arl", ["2024-01-01 06:00"])
    out = tmp_path / "ab.arl"

    result = concat([a, b], str(out))

    assert isinstance(result, Path)
    assert result == out
    with File(result) as merged:
        assert len(merged.times) == 2


def test_concat_keeps_an_existing_dest_unless_overwrite(tmp_path):
    a = write_arl(tmp_path / "a.arl", ["2024-01-01 00:00"])
    out = tmp_path / "out.arl"
    out.write_bytes(b"kept")

    assert concat([a], out) == out
    assert out.read_bytes() == b"kept"

    concat([a], out, overwrite=True)
    with File(out) as merged:
        assert len(merged.times) == 1


def test_concat_failure_keeps_old_dest_and_leaves_no_partial(tmp_path, monkeypatch):
    a = write_arl(tmp_path / "a.arl", ["2024-01-01 00:00"])
    b = write_arl(tmp_path / "b.arl", ["2024-01-01 06:00"])
    out = tmp_path / "ab.arl"
    out.write_bytes(b"an earlier output")
    copy = concat_module._copy_step
    calls = []

    def interrupted(src, out, position, n_bytes):
        # Fail on the second input, after the first has been written.
        calls.append(src)
        if len(calls) > 1:
            raise RuntimeError("interrupted")
        copy(src, out, position, n_bytes)

    monkeypatch.setattr(concat_module, "_copy_step", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        concat([a, b], out, overwrite=True)

    assert out.read_bytes() == b"an earlier output"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.arl", "ab.arl", "b.arl"]


def test_concat_single_path_acts_as_copy(tmp_path):
    a = write_arl(tmp_path / "a.arl", ["2024-01-01 00:00", "2024-01-01 06:00"])
    out = tmp_path / "copy.arl"

    concat([a], out)

    assert out.read_bytes() == a.read_bytes()


def test_concat_rejects_grid_mismatch(tmp_path):
    a = write_arl(tmp_path / "a.arl", ["2024-01-01 00:00"], grid=make_test_grid(20, 20))
    b = write_arl(tmp_path / "b.arl", ["2024-01-01 06:00"], grid=make_test_grid(25, 25))
    out = tmp_path / "out.arl"

    with pytest.raises(ValueError, match="Grid mismatch"):
        concat([a, b], out)


def test_concat_rejects_vertical_axis_mismatch(tmp_path):
    a = write_arl(
        tmp_path / "a.arl",
        ["2024-01-01 00:00"],
        vertical_axis=PressureAxis(levels=[0.0, 1000.0]),
    )
    b = write_arl(
        tmp_path / "b.arl",
        ["2024-01-01 06:00"],
        vertical_axis=PressureAxis(levels=[0.0, 925.0]),
    )
    out = tmp_path / "out.arl"

    with pytest.raises(ValueError, match="Vertical axis mismatch"):
        concat([a, b], out)


def test_concat_rejects_source_mismatch(tmp_path):
    a = write_arl(tmp_path / "a.arl", ["2024-01-01 00:00"], source="TEST")
    b = write_arl(tmp_path / "b.arl", ["2024-01-01 06:00"], source="OTHR")
    out = tmp_path / "out.arl"

    with pytest.raises(
        ValueError, match="Source mismatch.*b.arl.*'OTHR'.*a.arl.*'TEST'"
    ):
        concat([a, b], out)
    assert not out.exists()


def test_concat_rejects_duplicate_times(tmp_path):
    a = write_arl(tmp_path / "a.arl", ["2024-01-01 00:00", "2024-01-01 06:00"])
    b = write_arl(tmp_path / "b.arl", ["2024-01-01 06:00", "2024-01-01 12:00"])
    out = tmp_path / "out.arl"

    with pytest.raises(ValueError, match="appears in both"):
        concat([a, b], out)


def test_concat_rejects_bare_string_path(tmp_path):
    a = write_arl(tmp_path / "a.arl", ["2024-01-01 00:00"])
    out = tmp_path / "out.arl"

    with pytest.raises(TypeError, match="iterable of paths"):
        concat(str(a), out)


def test_concat_rejects_empty_paths(tmp_path):
    with pytest.raises(ValueError, match="at least one input file"):
        concat([], tmp_path / "out.arl")


def test_concat_rejects_dest_in_paths(tmp_path):
    a = write_arl(tmp_path / "a.arl", ["2024-01-01 00:00"])

    with pytest.raises(ValueError, match="same file as the input"):
        concat([a], a)


def test_concat_rejects_dest_hard_linked_to_an_input(tmp_path):
    a = write_arl(tmp_path / "a.arl", ["2024-01-01 00:00"])
    link = tmp_path / "link.arl"
    os.link(a, link)

    with pytest.raises(ValueError, match="same file as the input"):
        concat([a], link, overwrite=True)


def test_concat_keyword_names(tmp_path):
    a = write_arl(tmp_path / "a.arl", ["2024-01-01 00:00"])
    out = tmp_path / "out.arl"

    assert concat(paths=[a], dest=out) == out


def test_concat_rejects_empty_input_file(tmp_path):
    a = write_arl(tmp_path / "a.arl", ["2024-01-01 00:00"])
    empty = tmp_path / "empty.arl"
    empty.write_bytes(b"")
    out = tmp_path / "out.arl"

    with pytest.raises(ARLFormatError, match="empty.arl: holds no index record"):
        concat([a, empty], out)


# --- concat_by_time -------------------------------------------------------


def populate_hrrr_dir(directory):
    """Write 6-hourly single-time ARL files spanning two days into `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    times = [
        "2024-01-01 00:00",
        "2024-01-01 06:00",
        "2024-01-01 12:00",
        "2024-01-01 18:00",
        "2024-01-02 00:00",
        "2024-01-02 06:00",
    ]
    for time in times:
        stamp = pd.Timestamp(time)
        write_arl(directory / f"{stamp:%Y%m%d_%H}_hrrr", [time])
    return times


def test_concat_by_time_groups_by_day(tmp_path):
    src = tmp_path / "hrrr"
    out = tmp_path / "daily"
    populate_hrrr_dir(src)

    written = concat_by_time(
        src, out, freq="1D", pattern="*_hrrr", template="{time:%Y%m%d}_hrrr"
    )

    assert [p.name for p in written] == ["20240101_hrrr", "20240102_hrrr"]
    with File(written[0]) as day1, File(written[1]) as day2:
        assert day1.times == [
            pd.Timestamp("2024-01-01 00:00"),
            pd.Timestamp("2024-01-01 06:00"),
            pd.Timestamp("2024-01-01 12:00"),
            pd.Timestamp("2024-01-01 18:00"),
        ]
        assert day2.times == [
            pd.Timestamp("2024-01-02 00:00"),
            pd.Timestamp("2024-01-02 06:00"),
        ]


def test_concat_by_time_skips_hidden_files(tmp_path):
    """A killed run's hidden ``.partial`` file in the input folder is not an input."""
    src = tmp_path / "hrrr"
    populate_hrrr_dir(src)
    # Same valid time as an input, and a truncated copy: either would raise.
    (src / ".20240101_00_hrrr.abc123.partial").write_bytes(
        (src / "20240101_00_hrrr").read_bytes()[:100]
    )

    written = concat_by_time(src, tmp_path / "daily")

    assert [p.name for p in written] == ["20240101_arl", "20240102_arl"]

    # A pattern that asks for hidden files gets them.
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    write_arl(hidden / ".met.arl", ["2024-01-01 00:00"])
    written = concat_by_time(hidden, tmp_path / "hid_out", pattern=".*.arl")
    assert [p.name for p in written] == ["20240101_arl"]


def test_concat_by_time_skips_what_catalog_sets_aside(tmp_path):
    """Backups, damaged copies and lock files are not inputs, as `catalog` reads them."""
    src = tmp_path / "hrrr"
    populate_hrrr_dir(src)
    original = (src / "20240101_00_hrrr").read_bytes()
    for name in (
        "20240101_00_hrrr~",
        "20240101_00_hrrr.bad",
        "20240101_00_hrrr.partial",
    ):
        (src / name).write_bytes(original)
    (src / "20240101_00_hrrr.lock").write_text("not ARL")
    (src / "20240101_00_hrrr.lock.1").write_text("not ARL")

    written = concat_by_time(src, tmp_path / "daily")

    assert [p.name for p in written] == ["20240101_arl", "20240102_arl"]


def test_concat_by_time_writes_only_missing_bins(tmp_path):
    src = tmp_path / "hrrr"
    out = tmp_path / "daily"
    populate_hrrr_dir(src)
    kwargs = {"freq": "1D", "pattern": "*_hrrr", "template": "{time:%Y%m%d}_hrrr"}
    first, second = concat_by_time(src, out, **kwargs)
    first.write_bytes(b"kept")  # stands for a finished bin
    second.unlink()  # a bin the failed run did not reach

    written = concat_by_time(src, out, **kwargs)

    assert written == [first, second]
    assert first.read_bytes() == b"kept"
    with File(second) as day2:
        assert len(day2.times) == 2
    concat_by_time(src, out, overwrite=True, **kwargs)
    assert first.read_bytes() != b"kept"


def test_concat_by_time_respects_freq(tmp_path):
    src = tmp_path / "hrrr"
    out = tmp_path / "halfday"
    populate_hrrr_dir(src)

    written = concat_by_time(
        src, out, freq="12h", pattern="*_hrrr", template="{time:%Y%m%d_%H}_hrrr"
    )

    # Day 1 splits into 00Z (00,06) and 12Z (12,18); day 2 has just 00Z (00,06).
    assert [p.name for p in written] == [
        "20240101_00_hrrr",
        "20240101_12_hrrr",
        "20240102_00_hrrr",
    ]


def test_concat_by_time_start_end_filter(tmp_path):
    src = tmp_path / "hrrr"
    out = tmp_path / "daily"
    populate_hrrr_dir(src)

    written = concat_by_time(
        src,
        out,
        freq="1D",
        pattern="*_hrrr",
        template="{time:%Y%m%d}_hrrr",
        start="2024-01-02 00:00",
        end="2024-01-02 23:00",
    )

    assert [p.name for p in written] == ["20240102_hrrr"]
    with File(written[0]) as day2:
        assert len(day2.times) == 2


def test_concat_by_time_creates_output_dir(tmp_path):
    src = tmp_path / "hrrr"
    out = tmp_path / "nested" / "daily"
    populate_hrrr_dir(src)

    written = concat_by_time(
        src, out, freq="1D", pattern="*_hrrr", template="{time:%Y%m%d}_hrrr"
    )

    assert out.is_dir()
    assert all(p.exists() for p in written)


def test_concat_by_time_freq_is_keyword_only(tmp_path):
    src = tmp_path / "hrrr"
    populate_hrrr_dir(src)

    with pytest.raises(TypeError):
        concat_by_time(src, tmp_path / "daily", "1D")  # type: ignore[misc]

    written = concat_by_time(directory=src, dest_dir=tmp_path / "daily")
    assert [p.name for p in written] == ["20240101_arl", "20240102_arl"]


def test_concat_by_time_raises_on_no_matches(tmp_path):
    src = tmp_path / "hrrr"
    populate_hrrr_dir(src)

    with pytest.raises(ValueError, match="No files matched"):
        concat_by_time(src, tmp_path / "out", pattern="*.nope")


def test_concat_by_time_rejects_non_arl_file(tmp_path):
    src = tmp_path / "hrrr"
    populate_hrrr_dir(src)
    (src / "junk_hrrr").write_bytes(b"not an arl file")

    with pytest.raises(ValueError, match="Could not read an ARL index record"):
        concat_by_time(
            src, tmp_path / "out", pattern="*_hrrr", template="{time:%Y%m%d}_hrrr"
        )


def test_concat_by_time_rejects_file_straddling_bin(tmp_path):
    src = tmp_path / "hrrr"
    src.mkdir()
    # One file spanning 18Z Jan 1 to 00Z Jan 2 crosses the daily boundary.
    write_arl(src / "a_hrrr", ["2024-01-01 18:00", "2024-01-02 00:00"])
    out = tmp_path / "daily"

    with pytest.raises(ValueError, match="straddles a '1D' bin boundary"):
        concat_by_time(src, out, freq="1D", pattern="*_hrrr")
    assert not out.exists()


def test_concat_by_time_accepts_multi_time_file_within_bin(tmp_path):
    src = tmp_path / "hrrr"
    src.mkdir()
    write_arl(src / "a_hrrr", ["2024-01-01 00:00", "2024-01-01 06:00"])
    write_arl(src / "b_hrrr", ["2024-01-01 12:00", "2024-01-01 18:00"])

    written = concat_by_time(src, tmp_path / "daily", freq="1D", pattern="*_hrrr")

    assert [p.name for p in written] == ["20240101_arl"]
    with File(written[0]) as day:
        assert len(day.times) == 4


def test_concat_by_time_rejects_template_collision(tmp_path):
    src = tmp_path / "hrrr"
    out = tmp_path / "out"
    populate_hrrr_dir(src)

    # 6-hourly bins all format to the same daily filename.
    with pytest.raises(ValueError, match="gives the same filename"):
        concat_by_time(
            src, out, freq="6h", pattern="*_hrrr", template="{time:%Y%m%d}_hrrr"
        )
    assert not out.exists()


def test_concat_by_time_open_ended_start_or_end(tmp_path):
    src = tmp_path / "hrrr"
    populate_hrrr_dir(src)
    kwargs = {"pattern": "*_hrrr", "template": "{time:%Y%m%d}_hrrr"}

    from_day2 = concat_by_time(src, tmp_path / "a", start="2024-01-02", **kwargs)
    until_day1 = concat_by_time(src, tmp_path / "b", end="2024-01-01 23:00", **kwargs)

    assert [p.name for p in from_day2] == ["20240102_hrrr"]
    assert [p.name for p in until_day1] == ["20240101_hrrr"]


def test_concat_by_time_converts_aware_bounds_to_utc(tmp_path):
    src = tmp_path / "hrrr"
    populate_hrrr_dir(src)
    kwargs = {"pattern": "*_hrrr", "template": "{time:%Y%m%d}_hrrr"}

    # 17:00 in Denver on January 1 is 00:00 UTC on January 2.
    out = concat_by_time(src, tmp_path / "a", start="2024-01-01 17:00-07:00", **kwargs)

    assert [p.name for p in out] == ["20240102_hrrr"]
