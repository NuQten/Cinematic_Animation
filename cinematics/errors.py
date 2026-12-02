
"""Custom exception types for kinematic assembly and constraint errors."""


class JunctionError(Exception):
    """Raised when a joint or ground anchor violates topological or geometric requirements."""
