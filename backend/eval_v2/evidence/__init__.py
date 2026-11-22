"""Evidence catalog for accuracy and benchmark claims.

The catalog contains public citations and repository evidence only.  It never
downloads, stores, or embeds restricted media or lyric text.
"""

from .catalog import catalog_ids, load_catalog, validate_catalog

__all__ = ["catalog_ids", "load_catalog", "validate_catalog"]
