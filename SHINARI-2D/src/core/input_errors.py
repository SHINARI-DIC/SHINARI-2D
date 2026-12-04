"""Structured input failures without importing image/GUI libraries."""


class ImagePageReadError(OSError):
    """A TIFF page could not be decoded; ``page_number`` starts at 1."""

    def __init__(self, page_number: int, path: str):
        self.page_number = int(page_number)
        self.source_path = str(path)
        super().__init__(f"Cannot decode TIFF page {self.page_number}: {path}")

    def __reduce__(self):
        # Rebuild from the two constructor arguments so the exception survives pickling.
        return (type(self), (self.page_number, self.source_path))


class ImagingUserError(RuntimeError):
    """An image-processing failure with caller-provided recovery guidance.

    Callers supply a translated cause and next step in two lines, without
    exception class names, error numbers, or local paths. They log technical
    details separately. ``src.gui.user_errors.user_error_message`` displays
    nonempty guidance unchanged. The single constructor argument preserves
    the guidance when the exception is pickled and restored.
    """

    def __init__(self, guidance: str = ""):
        self.guidance = str(guidance)
        super().__init__(self.guidance)
