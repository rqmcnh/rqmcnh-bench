from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
import zipfile


REQUIRED_TEX_FILES: tuple[str, ...] = (
    "main.tex",
    "levers.tex",
    "methods_in_silico.tex",
    "results_in_silico.tex",
    "experimental_protocols.tex",
    "discussion.tex",
    "results_macros.tex",
    "dandi_macros.tex",
)

REQUIRED_BIB_FILES: tuple[str, ...] = ("references.bib",)

REQUIRED_FIGURES: tuple[str, ...] = (
    "fig_s1_saturation_and_loops.pdf",
    "fig_s2_dephasing_snr.pdf",
    "fig_s3_roc_power.pdf",
    "fig1_visibility_cliff.pdf",
    "fig2_adaptation_vs_drift.pdf",
    "fig3_power_and_confusion.pdf",
    "fig4_dandi_validation.pdf",
)

_INPUT_RE = re.compile(r"\\input\{([^}]+)\}")
_GRAPHICS_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")


def _strip_tex_comments(text: str) -> str:
    cleaned: list[str] = []
    for line in text.splitlines():
        m = re.search(r"(?<!\\)%", line)
        cleaned.append(line[: m.start()] if m else line)
    return "\n".join(cleaned)


def _audit_tex_references(
    tex_paths: list[Path],
    bundled_arcnames: set[str],
) -> list[str]:
    unresolved: list[str] = []
    for tp in tex_paths:
        body = _strip_tex_comments(tp.read_text(encoding="utf-8"))

        for target in _INPUT_RE.findall(body):
            rel = target if target.endswith(".tex") else f"{target}.tex"
            if rel not in bundled_arcnames:
                unresolved.append(f"{tp.name}: \\input{{{target}}} -> '{rel}' not in archive")

        for target in _GRAPHICS_RE.findall(body):
            if target not in bundled_arcnames and f"{target}.pdf" not in bundled_arcnames:
                unresolved.append(f"{tp.name}: \\includegraphics{{{target}}} not in archive")

    return unresolved


def build_overleaf_zip(
    tex_dir: Path,
    figures_dir: Path,
    out_zip: Path,
    figures_arc_prefix: str = "figures_paper2",
    allow_tbd: bool = False,
    allow_missing: bool = False,
    manifest_path: Path | None = None,
) -> tuple[Path, list[str]]:
    to_pack: list[tuple[Path, str]] = []
    missing: list[str] = []

    for fname in (*REQUIRED_TEX_FILES, *REQUIRED_BIB_FILES):
        src = tex_dir / fname
        if src.is_file():
            to_pack.append((src, fname))
        else:
            missing.append(str(src))

    for fig in REQUIRED_FIGURES:
        src = figures_dir / fig
        arcname = f"{figures_arc_prefix}/{fig}"
        if src.is_file():
            to_pack.append((src, arcname))
        else:
            missing.append(str(src))

    if manifest_path is not None:
        if manifest_path.is_file():
            to_pack.append((manifest_path, "pipeline_manifest.json"))
        else:
            missing.append(str(manifest_path))

    if missing and not allow_missing:
        msg = "Missing required Paper 2 artifact(s):\n  - " + "\n  - ".join(missing)
        raise FileNotFoundError(msg)

    macros_file = tex_dir / "results_macros.tex"
    if macros_file.is_file():
        macros_text = macros_file.read_text(encoding="utf-8")
        if ("\\tbd" in macros_text or "[TBD]" in macros_text) and not allow_tbd:
            raise ValueError(
                "results_macros.tex still contains [TBD] placeholders."
            )

    bundled_arcnames = {arc for _, arc in to_pack}
    tex_paths = [src for src, arc in to_pack if arc.endswith(".tex")]
    unresolved = _audit_tex_references(tex_paths, bundled_arcnames)
    if unresolved and not allow_missing:
        msg = "Unresolved LaTeX reference(s) detected:\n  - " + "\n  - ".join(unresolved)
        raise ValueError(msg)

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for src, arcname in to_pack:
            zf.write(src, arcname=arcname)

    return out_zip, [arc for _, arc in to_pack]
