# Architecture

This repository is a modular monolith. The runtime stays in one Python process, but each pipeline stage has a narrow responsibility.

## Data Flow

`document -> extraction -> linking -> document graph -> canonical substrate update`

## Stages

### `src/extraction/`
- calls the backend extraction interface
- applies deterministic within-document stabilization
- writes extraction debug artifacts

### `src/linking/`
- calls the backend link-inference interface
- remaps link endpoints after unit deduplication
- preserves backend-produced link debug artifacts

### `src/document_graph/`
- assembles the validated `DocumentRecord`
- validates unit/link integrity
- builds the per-document graph
- exports `units.json`, `links.json`, `document.json`, `graph.json`, and `config_snapshot.json`

### `src/global_merge/`
- applies the update operator `U(G, D)` to the global substrate
- maintains a legacy append-only global graph for compatibility
- maintains a canonical global graph without duplicate semantic edges
- appends provenance records separately from canonical semantic structure
- writes global merge debug artifacts

### `src/provenance/`
- centralizes edge evidence payload construction
- stores repeated-edge provenance separately from the canonical semantic graph
- keeps aggregation hooks explicit for later evaluation work

## Compatibility

Legacy modules under `src/graph/` remain as compatibility wrappers so the current tests and imports continue to work while the stage boundaries stay explicit.
