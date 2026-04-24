"""Central output path resolution for experiment runs and comparisons."""

from __future__ import annotations

from pathlib import Path


def resolve_run_condition(
    *,
    merge_mode: str,
    canonicalization_mode: str = "full",
    prompt_mode: str = "full",
) -> str:
    """Return the stable condition directory name for one experiment run."""
    if merge_mode == "append_only":
        return "append_only" if prompt_mode == "full" else "append_only_compact_prompt"
    if merge_mode != "canonical":
        raise ValueError(f"Unsupported merge mode: {merge_mode}")
    if prompt_mode == "compact" and canonicalization_mode == "full":
        return "compact_prompt"
    if prompt_mode == "compact":
        return f"canonical_{canonicalization_mode}_compact_prompt"
    return f"canonical_{canonicalization_mode}"


def resolve_run_namespace(
    *,
    backend: str | None = None,
    model_id: str | None = None,
    merge_mode: str,
    canonicalization_mode: str = "full",
    prompt_mode: str = "full",
) -> Path:
    """Return the model-relative run namespace under the output root."""
    namespace = model_id or backend
    if namespace is None:
        raise ValueError("Either model_id or backend must be provided.")
    condition = resolve_run_condition(
        merge_mode=merge_mode,
        canonicalization_mode=canonicalization_mode,
        prompt_mode=prompt_mode,
    )
    return Path(namespace) / condition


def resolve_run_output_dir(
    output_root: Path,
    *,
    backend: str | None = None,
    model_id: str | None = None,
    merge_mode: str,
    canonicalization_mode: str = "full",
    prompt_mode: str = "full",
) -> Path:
    """Return the absolute run output directory for one experiment condition."""
    return output_root / resolve_run_namespace(
        backend=backend,
        model_id=model_id,
        merge_mode=merge_mode,
        canonicalization_mode=canonicalization_mode,
        prompt_mode=prompt_mode,
    )


def resolve_comparison_output_dir(
    output_root: Path,
    *,
    backend: str | None = None,
    model_id: str | None = None,
    comparison_name: str,
) -> Path:
    """Return the output directory for a derived comparison artifact."""
    namespace = model_id or backend
    if namespace is None:
        raise ValueError("Either model_id or backend must be provided.")
    return output_root / namespace / "comparisons" / comparison_name


def legacy_run_output_dir_candidates(
    output_root: Path,
    *,
    backend: str,
    merge_mode: str,
    canonicalization_mode: str = "full",
    prompt_mode: str = "full",
) -> list[Path]:
    """Return legacy run directories that may exist before layout migrations."""
    condition = resolve_run_condition(
        merge_mode=merge_mode,
        canonicalization_mode=canonicalization_mode,
        prompt_mode=prompt_mode,
    )
    candidates = [output_root / backend / "runs" / condition]
    names: list[str] = []
    if merge_mode == "canonical" and canonicalization_mode == "full" and prompt_mode == "full":
        names.append(backend)
    elif merge_mode == "canonical" and canonicalization_mode == "weak" and prompt_mode == "full":
        names.append(f"{backend}_weak_canonical")
    elif merge_mode == "append_only" and prompt_mode == "full":
        names.append(f"{backend}_append_only")
    elif merge_mode == "canonical" and canonicalization_mode == "full" and prompt_mode == "compact":
        names.append(f"{backend}_compact_prompt")
    candidates.extend(output_root / name for name in names)
    return candidates


def legacy_run_summary_candidates(
    output_root: Path,
    *,
    backend: str,
    merge_mode: str,
    canonicalization_mode: str = "full",
    prompt_mode: str = "full",
) -> list[Path]:
    """Return legacy summary paths that may exist before layout migrations."""
    return [candidate / "summary.json" for candidate in legacy_run_output_dir_candidates(
        output_root,
        backend=backend,
        merge_mode=merge_mode,
        canonicalization_mode=canonicalization_mode,
        prompt_mode=prompt_mode,
    )]
