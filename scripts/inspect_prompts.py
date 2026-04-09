"""Prompt inspection utility.

python3 scripts/inspect_prompts.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backends.profiling import estimate_token_count
from src.schemas import ExtractionResultRecord, LinkInferenceResultRecord
from src.utils.prompts import load_prompt


@dataclass(slots=True)
class PromptInspection:
    """Computed inspection metadata for one prompt or assembled request."""

    name: str
    kind: str
    char_count: int
    token_count_est: int
    line_count: int
    includes_examples: bool
    includes_schema_json: bool
    repeated_rule_blocks: list[str]
    repeated_substrings: list[str]


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for prompt inspection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prompt-root",
        type=Path,
        default=Path("src/prompts"),
        help="Prompt directory to inspect.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/samples/sample1.txt"),
        help="Sample input used for assembled prompt inspection.",
    )
    parser.add_argument(
        "--threshold-tokens",
        type=int,
        default=800,
        help="Report prompts above this estimated token threshold.",
    )
    parser.add_argument(
        "--assembled",
        action="store_true",
        help="Include fully assembled extraction/linking request payloads.",
    )
    return parser


def main() -> int:
    """Inspect raw prompt templates and optional assembled requests."""
    args = build_parser().parse_args()
    inspections = inspect_prompt_templates(args.prompt_root)

    if args.assembled:
        source_text = args.input.read_text(encoding="utf-8")
        inspections.extend(inspect_assembled_prompts(args.prompt_root, source_text))

    print("prompt_report:")
    for inspection in inspections:
        print(
            json.dumps(
                {
                    "name": inspection.name,
                    "kind": inspection.kind,
                    "char_count": inspection.char_count,
                    "token_count_est": inspection.token_count_est,
                    "line_count": inspection.line_count,
                    "includes_examples": inspection.includes_examples,
                    "includes_schema_json": inspection.includes_schema_json,
                    "repeated_rule_blocks": inspection.repeated_rule_blocks,
                    "repeated_substrings": inspection.repeated_substrings,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )

    _print_compact_summary(inspections, threshold_tokens=args.threshold_tokens)
    return 0


def inspect_prompt_templates(prompt_root: Path) -> list[PromptInspection]:
    """Inspect every markdown prompt template under the prompt root."""
    inspections: list[PromptInspection] = []
    for prompt_path in sorted(prompt_root.glob("*.md")):
        content = load_prompt(prompt_path)
        stage_name = prompt_path.stem
        inspections.append(
            inspect_text(
                name=stage_name,
                kind="template",
                text=content,
            )
        )
    return inspections


def inspect_assembled_prompts(prompt_root: Path, source_text: str) -> list[PromptInspection]:
    """Inspect the extraction/linking prompts after dynamic request assembly."""
    extract_prompt = load_prompt(prompt_root / "extract_units.md")
    link_prompt = load_prompt(prompt_root / "infer_links.md")
    extraction_schema = ExtractionResultRecord.model_json_schema()
    linking_schema = LinkInferenceResultRecord.model_json_schema()

    placeholder_units = [
        {
            "unit_id": "u1",
            "unit_type": "claim",
            "canonical_text": "placeholder claim",
            "label": "Placeholder Claim",
            "description": "Placeholder description",
            "source_span": "placeholder span",
        },
        {
            "unit_id": "u2",
            "unit_type": "observation",
            "canonical_text": "placeholder observation",
            "label": "Placeholder Observation",
            "description": "Placeholder description",
            "source_span": "placeholder span",
        },
    ]

    extraction_request = _assemble_json_operation_prompt(
        system_prompt=extract_prompt,
        user_payload={"source_text": source_text, "task": "Extract semantic units in JSON."},
        schema=extraction_schema,
    )
    linking_request = _assemble_json_operation_prompt(
        system_prompt=link_prompt,
        user_payload={
            "source_text": source_text,
            "units": placeholder_units,
            "task": "Infer typed links in JSON.",
        },
        schema=linking_schema,
    )

    return [
        inspect_text(name="extract_units", kind="assembled", text=extraction_request),
        inspect_text(name="infer_links", kind="assembled", text=linking_request),
    ]


def inspect_text(*, name: str, kind: str, text: str) -> PromptInspection:
    """Inspect one prompt body or assembled request."""
    return PromptInspection(
        name=name,
        kind=kind,
        char_count=len(text),
        token_count_est=estimate_token_count(text),
        line_count=len(text.splitlines()) or 1,
        includes_examples=_includes_examples(text),
        includes_schema_json=_includes_schema_json(text),
        repeated_rule_blocks=_find_repeated_rule_blocks(text),
        repeated_substrings=_find_obvious_repeated_substrings(text),
    )


def _assemble_json_operation_prompt(
    *,
    system_prompt: str,
    user_payload: dict[str, Any],
    schema: dict[str, Any],
) -> str:
    """Mirror the backend's extraction/linking request assembly for inspection."""
    system_content = (
        f"{system_prompt}\n\n"
        "You must respond with JSON only. "
        "Do not include markdown fences, commentary, or prose."
    )
    user_content = json.dumps(
        {
            "instruction": "Return JSON only.",
            "schema": schema,
            "input": user_payload,
        },
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    return f"system: {system_content}\nuser: {user_content}"


def _includes_examples(text: str) -> bool:
    """Detect whether a prompt appears to contain explicit examples."""
    lowered = text.lower()
    return (
        "example" in lowered
        or "for example" in lowered
        or "prefer `" in lowered
        or "such as `" in lowered
        or "```" in text
    )


def _includes_schema_json(text: str) -> bool:
    """Detect whether a prompt includes inline schema-like JSON content."""
    lowered = text.lower()
    return '"properties"' in lowered or '"required"' in lowered or '"type"' in lowered or '"schema"' in lowered


def _find_repeated_rule_blocks(text: str) -> list[str]:
    """Detect duplicated requirement lines after lightweight normalization."""
    normalized_lines = [
        _normalize_rule_line(line)
        for line in text.splitlines()
        if line.strip().startswith("-")
    ]
    counts = Counter(line for line in normalized_lines if line)
    return [line for line, count in counts.items() if count > 1][:5]


def _normalize_rule_line(line: str) -> str:
    """Normalize a bullet line for duplicate detection."""
    collapsed = " ".join(line.strip().lower().split())
    collapsed = re.sub(r"^[\-\*\d\.\)\s]+", "", collapsed)
    return collapsed


def _find_obvious_repeated_substrings(text: str) -> list[str]:
    """Find repeated long substrings that usually indicate prompt duplication."""
    fragments = re.findall(r"[A-Za-z][A-Za-z0-9_,`\-\s]{24,}", text)
    normalized = [" ".join(fragment.split()) for fragment in fragments]
    counts = Counter(fragment for fragment in normalized if len(fragment) >= 24)
    repeated = [fragment for fragment, count in counts.items() if count > 1]
    return repeated[:5]


def _print_compact_summary(inspections: list[PromptInspection], *, threshold_tokens: int) -> None:
    """Print compact summary views for prompt review."""
    longest = sorted(inspections, key=lambda item: item.token_count_est, reverse=True)[:5]
    over_threshold = [item for item in inspections if item.token_count_est > threshold_tokens]

    print("longest_prompts:")
    for item in longest:
        print(
            json.dumps(
                {
                    "name": item.name,
                    "kind": item.kind,
                    "token_count_est": item.token_count_est,
                    "char_count": item.char_count,
                    "line_count": item.line_count,
                },
                sort_keys=True,
            )
        )

    print(f"prompts_over_threshold: {threshold_tokens}")
    for item in over_threshold:
        print(
            json.dumps(
                {
                    "name": item.name,
                    "kind": item.kind,
                    "token_count_est": item.token_count_est,
                },
                sort_keys=True,
            )
        )

    repeated_signals = [
        {
            "name": item.name,
            "kind": item.kind,
            "repeated_rule_blocks": item.repeated_rule_blocks,
            "repeated_substrings": item.repeated_substrings,
        }
        for item in inspections
        if item.repeated_rule_blocks or item.repeated_substrings
    ]
    print("repetition_signals:")
    for item in repeated_signals:
        print(json.dumps(item, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
