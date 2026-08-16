"""Importing app.tools registers every tool (read + write) into the shared
`registry`. Import this package (or app.tools.read / app.tools.write
directly) before calling registry.call()."""

from app.tools import read, write  # noqa: F401
from app.tools.registry import registry

__all__ = ["registry"]
