"""Exception and warning classes for malformed ARL file content."""

__all__ = ["ARLFormatError", "ARLFormatWarning"]


class ARLFormatError(ValueError):
    """
    Raised when file content is not valid ARL.

    Examples are an unparseable record header or index record, a file whose
    size is not a whole number of records, or a time step that is repeated
    with different content. Subclasses ``ValueError`` so existing
    ``except ValueError`` handlers still catch it.

    Bad arguments (programmer errors) still raise plain ``ValueError`` or
    ``TypeError``; this class is only for problems with the bytes on disk.
    """


class ARLFormatWarning(UserWarning):
    """
    Warning for recoverable irregularities in ARL file content.

    For example, some NOAA archive files repeat a whole time step with
    byte-identical content; the repeated copy is ignored with this warning.
    Writing warns with it too, for a uniform field smaller than ARL's packing
    precision, which reads back as zero past its first column.
    """


class _UniformFieldWarning(ARLFormatWarning):
    """Packing a uniform field below ARL's precision; keeps which field, for `extract_subset`."""

    def __init__(self, message: str, variable: str, level: int):
        super().__init__(message)
        self.variable = variable
        self.level = level
