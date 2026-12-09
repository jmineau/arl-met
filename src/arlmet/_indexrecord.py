"""Binary codecs for ARL index records: VarInfo, LvlInfo, and IndexRecord."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, BinaryIO, ClassVar

import pandas as pd

from arlmet._exceptions import ARLFormatError
from arlmet._grid import Grid, Projection
from arlmet._header import Header, format_fixed_width_float, split_grid_component
from arlmet._time import ensure_timestamp
from arlmet.vertical import VerticalAxis

__all__ = ["IndexRecord", "LvlInfo", "VarInfo"]


def _derive_index_forecast(
    record_forecasts: Iterable[int], explicit_forecast: int | None = None
) -> int:
    """
    Derive an index-record forecast from per-record forecasts.

    If an explicit forecast is provided, use it directly. Otherwise, use the
    lowest non-negative forecast from the records, or -1 if all are missing.
    """
    if explicit_forecast is not None:
        return explicit_forecast

    nonnegative_forecasts = sorted(
        int(value) for value in record_forecasts if int(value) >= 0
    )
    return nonnegative_forecasts[0] if nonnegative_forecasts else -1


def _index_bytes(entries_per_level: Iterable[int]) -> int:
    """Bytes of an index record, its header included, with this many entries at each level."""
    # Each level is a 6-byte height and a 2-byte count; each entry is 8 bytes
    # (see IndexRecord._serialize_extended).
    return (
        Header.N_BYTES
        + IndexRecord.N_BYTES_FIXED
        + sum(8 + 8 * n for n in entries_per_level)
    )


def _check_index_fits(
    index_bytes: int, record_length: int, *, nx: int, ny: int
) -> None:
    """Raise if an index record of *index_bytes* does not fit a record of *record_length* bytes (an *nx* by *ny* grid's)."""
    if index_bytes > record_length:
        raise ValueError(
            "The grid is too small to encode an ARL index record: it needs "
            f"{index_bytes} bytes, but each record is only {record_length} bytes "
            f"for grid {nx}x{ny}. The grid must have at least "
            f"{index_bytes - Header.N_BYTES} cells (nx*ny). Use a larger bbox, "
            "or fewer levels or variables."
        )


@dataclass
class VarInfo:
    """Checksum and reserved-byte metadata for one variable within an index record."""

    checksum: int
    reserved: str


@dataclass
class LvlInfo:
    """
    Information about a single vertical level.

    Parameters
    ----------
    level : int
        Level index.
    height : float
        Height in units of the vertical coordinate system.
    variables : list[tuple[str, VarInfo]]
        Each record on the level, in stream order: its variable name and its
        VarInfo (checksum and reserved). A ``DIF*`` name can appear more than
        once, as when two difference records follow one parent.
    """

    level: int
    height: float
    variables: list[tuple[str, VarInfo]]


@dataclass(frozen=True)
class IndexRecord:
    """
    Index record describing one ARL time step and its contained variables.

    Index records are immutable value objects; use :func:`dataclasses.replace`
    to derive a modified copy.

    Parameters
    ----------
    header : Header
        The header information for the index record.
    source : str
        Source identifier (4 characters).
    forecast : int
        Forecast hour.
    minutes : int
        Minutes after the hour.
    pole_lat : float
        Pole latitude position of the grid projection.
        For lat-lon grids: max latitude of the grid.
    pole_lon : float
        Pole longitude position of the grid projection.
        For lat-lon grids: max longitude of the grid.
    tangent_lat : float
        Reference latitude at which the grid spacing is defined.
        For conical and mercator projections, this is the latitude
        at which the grid touches the surface.
        For lat-lon grids: grid spacing in degrees latitude.
    tangent_lon : float
        Reference longitude at which the grid spacing is defined.
        For conical and mercator projections, this is the longitude
        at which the grid touches the surface.
        For lat-lon grids: grid spacing in degrees longitude.
    grid_size : float
        Grid spacing in km at the reference position.
        For lat-lon grids: value of zero signals that the grid is a lat-lon grid.
    orientation : float
        Angle at the reference point made by the y-axis and the local direction of north.
        For lat-lon grids: 0
    cone_angle : float
        Angle between the axis and the surface of the cone.
        For regular projections it equals the latitude at which the grid is tangent to the earth's surface.
        Stereographic: ±90, Mercator: 0, Lambert Conformal: 0 ~ 90
        For lat-lon grids: 0
    sync_x : float
        Grid x-coordinate used to equate a position on the grid with a position on earth.
        This is a unitless grid index (FORTRAN 1-based).
    sync_y : float
        Grid y-coordinate used to equate a position on the grid with a position on earth.
        This is a unitless grid index (FORTRAN 1-based).
    sync_lat : float
        Earth latitude corresponding to the grid position (sync_x, sync_y).
        For lat-lon grids: latitude of the (0,0) grid point position.
    sync_lon : float
        Earth longitude corresponding to the grid position (sync_x, sync_y).
        For lat-lon grids: longitude of the (0,0) grid point position.
    reserved : float
        Twelfth projection field; holds the vertical-axis pressure offset.
    nx : int
        Number of grid points in the x-direction (columns). This is the full
        size: the index record stores only ``nx % 1000`` and the header's grid
        letters carry the thousands (see ``Header.grid``).
    ny : int
        Number of grid points in the y-direction (rows), full size as ``nx``.
    nz : int
        Number of vertical levels.
    vertical_flag : int
        Vertical coordinate system type (1=sigma, 2=pressure, 3=terrain,
        4=hybrid, 5=WRF).
    levels : sequence of LvlInfo
        Variable manifests for each stored vertical level.

    Attributes
    ----------
    N_BYTES_FIXED : int
        Number of bytes in the fixed portion of the index record (108 bytes).
    index_length : int
        Serialized length in bytes of the fixed plus variable portions
        (excluding the 50-byte header), computed from the current fields.
    time : pd.Timestamp
        The valid time of the record, calculated from the header time and minutes.
    grid : Grid
        Horizontal grid built from the projection fields and ``nx``/``ny``.
    vertical_axis : VerticalAxis
        Vertical axis built from ``vertical_flag``, level heights, and ``reserved``.

    Methods
    -------
    from_position(file, position)
        Read and parse an index record from a file handle.
    tobytes()
        Serialize the exact used bytes of the index record.
    to_record_bytes(record_length)
        Serialize the index record padded to one ARL record.

    Raises
    ------
    ValueError
        If ``header.grid`` does not carry the thousands of ``nx``/``ny``, or
        :meth:`to_record_bytes` is given a record too short for the index
        record (a grid too small for its levels and variables).

    Examples
    --------
    >>> import pandas as pd
    >>> from arlmet.record import Header
    >>> from arlmet.record import IndexRecord
    >>> header = Header(
    ...     year=2024,
    ...     month=7,
    ...     day=18,
    ...     hour=0,
    ...     forecast=0,
    ...     level=0,
    ...     grid=(0, 0),
    ...     variable="INDX",
    ...     exponent=0,
    ...     precision=0.0,
    ...     initial_value=0.0,
    ... )
    >>> isinstance(header.time, pd.Timestamp)
    True
    """

    header: Header = field(repr=False)
    source: str
    forecast: int
    minutes: int
    pole_lat: float
    pole_lon: float
    tangent_lat: float
    tangent_lon: float
    grid_size: float
    orientation: float
    cone_angle: float
    sync_x: float
    sync_y: float
    sync_lat: float
    sync_lon: float
    reserved: float
    nx: int
    ny: int
    nz: int
    vertical_flag: int
    levels: Sequence[LvlInfo]

    N_BYTES_FIXED: ClassVar[int] = 108

    def __post_init__(self) -> None:
        """Check that the header grid letters match ``nx``/``ny``."""
        thousands = (
            split_grid_component(self.nx)[0],
            split_grid_component(self.ny)[0],
        )
        if tuple(self.header.grid) != thousands:
            raise ValueError(
                f"header.grid {tuple(self.header.grid)} does not match the "
                f"thousands of nx={self.nx}, ny={self.ny} (expected {thousands})."
            )

    @classmethod
    def from_position(cls, file: BinaryIO, position: int) -> "IndexRecord":
        """
        Create an IndexRecord by reading from a file at a specific position.

        Parameters
        ----------
        file : file-like object
            The file to read from.
        position : int
            The byte position in the file where the index record starts.

        Returns
        -------
        IndexRecord
            The parsed IndexRecord object.

        Raises
        ------
        EOFError
            If ``position`` is at the end of the file.
        ARLFormatError
            If the bytes at ``position`` are not a valid index record.
        """
        file.seek(position)

        header_bytes = file.read(Header.N_BYTES)
        if not header_bytes:
            raise EOFError(
                f"Reached end of file while reading header at position {position}"
            )

        try:
            header = Header.from_bytes(header_bytes)

            if header.variable != "INDX":
                raise ARLFormatError(
                    f"Expected 'INDX' record, found '{header.variable}'"
                )

            fixed = IndexRecord._parse_fixed(data=file.read(IndexRecord.N_BYTES_FIXED))
            index_length = fixed.pop("index_length")
            extended = file.read(index_length - IndexRecord.N_BYTES_FIXED)
            levels = IndexRecord._parse_extended(data=extended, nz=fixed["nz"])
        except ARLFormatError as exc:
            # Add the byte position; File._scan adds the file path on top.
            raise ARLFormatError(
                f"Invalid index record at byte {position}: {exc}"
            ) from exc
        # The fixed portion stores the grid size below 1000; the header's grid
        # letters carry the thousands.
        fixed["nx"] += header.grid[0]
        fixed["ny"] += header.grid[1]
        return IndexRecord(header=header, **fixed, levels=levels)

    @property
    def index_length(self) -> int:
        """Serialized length of the fixed plus variable portions, in bytes."""
        return self.N_BYTES_FIXED + len(self._serialize_extended())

    def _serialize_fixed(self, index_length: int) -> bytes:
        """Serialize the fixed 108-byte portion of the index record."""
        if self.forecast > 999:
            raise ValueError(
                f"Forecast hour {self.forecast} does not fit the index record's "
                "three characters (the most is 999)."
            )
        values = [
            self.pole_lat,
            self.pole_lon,
            self.tangent_lat,
            self.tangent_lon,
            self.grid_size,
            self.orientation,
            self.cone_angle,
            self.sync_x,
            self.sync_y,
            self.sync_lat,
            self.sync_lon,
            self.reserved,
        ]
        proj = "".join(format_fixed_width_float(value, 7) for value in values)
        fixed = (
            f"{self.source:<4}"
            f"{self.forecast:3d}"
            f"{self.minutes:2d}"
            f"{proj}"
            f"{self.nx % 1000:3d}"
            f"{self.ny % 1000:3d}"
            f"{self.nz:3d}"
            f"{self.vertical_flag:2d}"
            f"{index_length:4d}"
        )
        if len(fixed) != self.N_BYTES_FIXED:
            raise ValueError(
                f"Fixed index serialization produced {len(fixed)} bytes, expected {self.N_BYTES_FIXED}."
            )
        return fixed.encode("ascii")

    def _serialize_extended(self) -> bytes:
        """Serialize the variable-length level/variable portion of the index record."""
        chunks: list[str] = []
        for level in self.levels:
            chunks.append(format_fixed_width_float(level.height, 6))
            chunks.append(f"{len(level.variables):2d}")
            for name, info in level.variables:
                reserved = (info.reserved or " ")[:1]
                chunks.append(f"{name:<4}{info.checksum:3d}{reserved}")
        return "".join(chunks).encode("ascii")

    def tobytes(self) -> bytes:
        """Serialize the exact used bytes of the index record, including its header."""
        extended = self._serialize_extended()
        fixed = self._serialize_fixed(index_length=self.N_BYTES_FIXED + len(extended))
        return self.header.tobytes() + fixed + extended

    def to_record_bytes(self, record_length: int) -> bytes:
        """Serialize the index record padded to one full ARL record."""
        raw = self.tobytes()
        _check_index_fits(len(raw), record_length, nx=self.nx, ny=self.ny)
        return raw.ljust(record_length, b" ")

    @staticmethod
    def _parse_fixed(data: bytes) -> dict[str, Any]:
        """
        Parse the fixed 108-byte portion of an index record from raw bytes.

        Parameters
        ----------
        data : bytes
            Raw bytes containing the fixed portion of the index record.
            108 bytes expected.

        Returns
        -------
        dict
            Parsed fields as a dictionary. ``nx``/``ny`` are the raw values
            below 1000, and ``index_length`` is the stored length.
        """
        if len(data) < IndexRecord.N_BYTES_FIXED:
            raise ARLFormatError(
                f"IndexRecord fixed portion must be at least {IndexRecord.N_BYTES_FIXED} bytes, "
                f"got {len(data)}"
            )

        fixed = data[: IndexRecord.N_BYTES_FIXED].decode("ascii", errors="ignore")
        try:
            return IndexRecord._parse_fixed_fields(fixed)
        except ValueError as exc:
            raise ARLFormatError(
                f"Cannot parse fixed index-record fields from {fixed!r}: {exc}"
            ) from exc

    @staticmethod
    def _parse_fixed_fields(fixed: str) -> dict[str, Any]:
        """Decode the fixed index-record fields; raises ValueError on bad text."""
        fields: dict[str, Any] = {}
        fields["source"] = fixed[:4].strip()
        fields["forecast"] = int(fixed[4:7].strip())
        fields["minutes"] = int(fixed[7:9].strip())

        proj_section = fixed[9 : 9 + 12 * 7]
        proj_names = [
            "pole_lat",
            "pole_lon",
            "tangent_lat",
            "tangent_lon",
            "grid_size",
            "orientation",
            "cone_angle",
            "sync_x",
            "sync_y",
            "sync_lat",
            "sync_lon",
            "reserved",
        ]
        for i in range(12):
            start = i * 7
            end = start + 7
            # Kept as stored, as HYSPLIT reads them (metset.f: `12F7.0`): on a
            # lat/lon grid whether a longitude is 235 or -125 changes where
            # HYSPLIT puts the grid (gblset.f, gbl2xy.f).
            fields[proj_names[i]] = float(proj_section[start:end].strip())

        grid_section = fixed[93:102]
        fields["nx"] = int(grid_section[0:3].strip())
        fields["ny"] = int(grid_section[3:6].strip())
        fields["nz"] = int(grid_section[6:9].strip())

        fields["vertical_flag"] = int(fixed[102:104].strip())
        fields["index_length"] = int(fixed[104:108].strip())

        return fields

    @staticmethod
    def _parse_extended(data: bytes, nz: int) -> list[LvlInfo]:
        """
        Parse the variable-length portion of an index record.

        Parameters
        ----------
        data : bytes
            Raw bytes containing the extended portion of the index record.
        nz : int
            Number of vertical levels (from the fixed portion).

        Returns
        -------
        list[LvlInfo]
            List of LvlInfo objects for each vertical level.
        """
        extended = data.decode("ascii", errors="ignore")
        try:
            return IndexRecord._parse_levels(extended, nz)
        except ValueError as exc:
            raise ARLFormatError(
                f"Cannot parse level/variable manifest of index record: {exc}"
            ) from exc

    @staticmethod
    def _parse_levels(extended: str, nz: int) -> list[LvlInfo]:
        """Decode the per-level manifests; raises ValueError on bad text."""
        lvls = []
        cursor = 0
        for i in range(nz):
            height = float(extended[cursor : cursor + 6].strip())

            vars: list[tuple[str, VarInfo]] = []
            num_vars = int(extended[cursor + 6 : cursor + 8].strip())
            for j in range(num_vars):
                start = cursor + 8 + j * 8
                end = start + 8
                name = extended[start : start + 4].strip()
                info = VarInfo(
                    checksum=int(extended[start + 4 : start + 7].strip()),
                    reserved=extended[start + 7 : end].strip(),
                )
                vars.append((name, info))

            lvls.append(LvlInfo(level=i, height=height, variables=vars))
            cursor += 8 + num_vars * 8

        return lvls

    @property
    def time(self) -> pd.Timestamp:
        """Valid time calculated from header time plus minutes offset."""
        return ensure_timestamp(self.header.time + pd.Timedelta(minutes=self.minutes))

    @property
    def grid(self) -> Grid:
        """Construct a Grid from the index record's projection parameters."""
        proj = Projection(
            pole_lat=self.pole_lat,
            pole_lon=self.pole_lon,
            tangent_lat=self.tangent_lat,
            tangent_lon=self.tangent_lon,
            grid_size=self.grid_size,
            orientation=self.orientation,
            cone_angle=self.cone_angle,
            sync_x=self.sync_x,
            sync_y=self.sync_y,
            sync_lat=self.sync_lat,
            sync_lon=self.sync_lon,
        )
        return Grid(projection=proj, nx=self.nx, ny=self.ny)

    @property
    def vertical_axis(self) -> VerticalAxis:
        """Construct the vertical axis definition from the index record."""
        return VerticalAxis.from_flag(
            self.vertical_flag,
            levels=[lvl.height for lvl in self.levels],
            offset=self.reserved,
        )


def index_for_step(
    time: pd.Timestamp,
    *,
    source: str,
    forecast: int,
    grid: Grid,
    vertical_axis: VerticalAxis,
    entries: Iterable[tuple[int, str, VarInfo]],
) -> IndexRecord:
    """
    Build the index record of the time step at *time*.

    *entries* lists ``(level, variable, VarInfo)`` in file order; a level takes
    its height from *vertical_axis*, and every writer builds its index records
    here so that they agree.
    """
    by_level: dict[int, list[tuple[str, VarInfo]]] = {
        level: [] for level in range(len(vertical_axis.levels))
    }
    for level, name, info in entries:
        by_level[level].append((name, info))
    levels = [
        LvlInfo(level=level, height=float(height), variables=by_level[level])
        for level, height in enumerate(vertical_axis.levels)
    ]
    projection = grid.projection
    header = Header(
        year=time.year,
        month=time.month,
        day=time.day,
        hour=time.hour,
        forecast=forecast,
        level=0,
        grid=(split_grid_component(grid.nx)[0], split_grid_component(grid.ny)[0]),
        variable="INDX",
        exponent=0,
        precision=0.0,
        initial_value=0.0,
    )
    return IndexRecord(
        header=header,
        source=source,
        forecast=forecast,
        minutes=time.minute,
        pole_lat=projection.pole_lat,
        pole_lon=projection.pole_lon,
        tangent_lat=projection.tangent_lat,
        tangent_lon=projection.tangent_lon,
        grid_size=projection.grid_size,
        orientation=projection.orientation,
        cone_angle=projection.cone_angle,
        sync_x=projection.sync_x,
        sync_y=projection.sync_y,
        sync_lat=projection.sync_lat,
        sync_lon=projection.sync_lon,
        reserved=vertical_axis.offset,
        nx=grid.nx,
        ny=grid.ny,
        nz=len(levels),
        vertical_flag=vertical_axis.flag,
        levels=levels,
    )
