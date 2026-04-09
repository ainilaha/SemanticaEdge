"""Backend-specific substrate update stages."""

from .base import GlobalGraphMergeResult, export_global_merge_debug
from .merge import merge_into_global_graph

__all__ = ["GlobalGraphMergeResult", "export_global_merge_debug", "merge_into_global_graph"]
