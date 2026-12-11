"""Document ingestion package."""

from fin_extract.ingestion.models import DocumentSection, IngestedDocument
from fin_extract.ingestion.router import ingest_document

__all__ = ["DocumentSection", "IngestedDocument", "ingest_document"]
