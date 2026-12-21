"""Circuit dimensions shared by array, framework and financial layers."""

from numbers import Integral

from .errors import ValidationError

CircuitShape = tuple[int, int]


def circuit_dimensions(features: int | None, shape: CircuitShape | None = None) -> CircuitShape:
    """Allocate a feature index plus a reference state and a binary reduction depth."""
    if shape is not None:
        if (
            not isinstance(shape, tuple)
            or len(shape) != 2
            or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in shape)
        ):
            raise ValidationError(
                "circuit_shape must be a pair of positive integers (width, depth)."
            )
        return int(shape[0]), int(shape[1])
    if features is None:
        raise ValidationError("Provide in_features or circuit_shape, or fit on data first.")
    if isinstance(features, bool) or not isinstance(features, Integral) or features < 1:
        raise ValidationError("Feature count must be a positive integer.")
    width = int(features).bit_length()
    return width, max(1, (width - 1).bit_length())
