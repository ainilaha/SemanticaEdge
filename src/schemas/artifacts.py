"""Pydantic schemas for validated semantic artifacts."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class SemanticUnitRecord(BaseModel):
    """Atomic semantic unit extracted from source material."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    unit_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    description: str = Field(min_length=1)
    source_span: str = Field(min_length=1)


class LinkRecord(BaseModel):
    """Typed semantic link between two units."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_unit_id: str = Field(min_length=1)
    target_unit_id: str = Field(min_length=1)
    relation_type: str = Field(min_length=1)
    evidence: str = Field(min_length=1)


class DocumentRecord(BaseModel):
    """Validated extraction result for one source document."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    units: list[SemanticUnitRecord] = Field(default_factory=list)
    links: list[LinkRecord] = Field(default_factory=list)


class WikiPageRecord(BaseModel):
    """Structured wiki page derived from semantic artifacts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    slug: str = Field(min_length=1)
    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    unit_ids: list[str] = Field(default_factory=list)
