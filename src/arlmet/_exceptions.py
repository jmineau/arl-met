"""Exception and warning classes for malformed ARL file content."""

import warnings
from collections.abc import Iterator
from contextlib import contextmanager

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


@contextmanager
def summarize_uniform_fields(stacklevel: int = 1) -> Iterator[None]:
    """
    Warn once, after the block, for the uniform fields it packed below ARL's precision.

    Each such field warns on its own (:class:`_UniformFieldWarning`); the block's
    are caught and reported as one :class:`ARLFormatWarning` naming each variable
    and its levels. Other warnings pass through. ``stacklevel`` counts from the
    function that holds the ``with`` block, as :func:`warnings.warn`'s does.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield
    levels_by_variable: dict[str, set[int]] = {}
    for w in caught:
        if isinstance(w.message, _UniformFieldWarning):
            levels_by_variable.setdefault(w.message.variable, set()).add(
                w.message.level
            )
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    if levels_by_variable:
        fields = "; ".join(
            f"{name} at levels {', '.join(map(str, sorted(levels)))}"
            for name, levels in sorted(levels_by_variable.items())
        )
        warnings.warn(
            "Uniform fields below ARL's packing precision read back as zero past "
            f"the first column, in arl-met and in HYSPLIT: {fields}.",
            ARLFormatWarning,
            # Two more frames: this generator and contextlib's __exit__.
            stacklevel=stacklevel + 2,
        )
