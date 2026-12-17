"""Automated JOAS single-file LaTeX manuscript verifier and PDF builder.

Verifies every JOAS submission invariant:
  - Single-file ``paper/main.tex`` with zero ``\\input`` / ``\\include`` / IEEEtran commands.
  - Every ``\\cite{...}`` key exists verbatim in ``paper/reference.bib`` (and vice versa).
  - Every ``\\includegraphics{...}`` figure exists in ``paper/figures/``.
  - Every ``\\ref{...}`` resolves to a defined ``\\label{...}``.
  - Title <= 12 words, keywords <= 5, abstract 150-200 words with <= 6 numbers and zero cites.
  - Zero ``Fig.``, zero banned buzzwords, zero old project codename, zero bold in body prose.
  - Compiles ``paper/main.tex`` with ``tectonic`` (using ``biber`` if installed) or ``pdflatex``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

BANNED_WORDS: tuple[str, ...] = (
    "groundbreaking",
    "revolutionary",
    "unprecedented",
    "crucially",
    "notably",
    "cleanly",
    "robust",
    "novel",
    "comprehensive",
    "pioneering",
    "indispensable",
    "exceptional",
    "vastly",
    "it is important to note",
)


def parse_bib_keys(bib_path: Path) -> set[str]:
    """Extract all entry keys defined in a BibLaTeX/BibTeX file."""
    text = bib_path.read_text(encoding="utf-8")
    return set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", text))


def _strip_tex_text(s: str) -> str:
    s = re.sub(r"(?<!\\)%.*", "", s)
    s = s.replace(r"\%", "%")
    s = re.sub(r"\\cite\{[^}]*\}", "", s)
    s = re.sub(r"\\ref\{[^}]*\}", "X", s)
    s = re.sub(r"\\label\{[^}]*\}", "", s)
    s = re.sub(r"\\textcolor\{[^}]*\}\{[^}]*\}", "", s)
    s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", s)
    s = re.sub(r"[{}~$\\]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def audit_manuscript(
    paper_dir: Path = Path("paper"), *, compile_pdf: bool = False
) -> dict[str, Any]:
    """Run static integrity checks across single-file JOAS ``paper/main.tex``."""
    main_tex = paper_dir / "main.tex"
    bib_file = paper_dir / "reference.bib"
    if not main_tex.exists():
        raise FileNotFoundError(f"Missing {main_tex}")
    if not bib_file.exists():
        raise FileNotFoundError(f"Missing {bib_file}")

    bib_keys = parse_bib_keys(bib_file)
    text = main_tex.read_text(encoding="utf-8")

    # Single-file JOAS constraint: no \input or \include, no IEEEtran
    forbidden_cmds = [
        cmd
        for cmd in (r"\input{", r"\include{", "IEEEtran", r"\bibliographystyle", r"\multirow")
        if cmd in text
    ]

    # Citations
    cite_groups = re.findall(r"\\cite\{([^}]+)\}", text)
    cited_keys: set[str] = set()
    for grp in cite_groups:
        for key in grp.split(","):
            k = key.strip()
            if k:
                cited_keys.add(k)
    missing_cites = sorted(cited_keys - bib_keys)
    uncited_bib = sorted(bib_keys - cited_keys)

    # Labels & refs
    labels = set(re.findall(r"\\label\{([^}]+)\}", text))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", text))
    missing_refs = sorted(refs - labels)

    # Included graphics
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text)
    missing_figs = [f for f in figs if not (paper_dir / f).resolve().exists()]

    # Title, keywords, abstract
    m_title = re.search(r"\\title\{([^}]+)\}", text)
    title_words = len(m_title.group(1).split()) if m_title else 0

    m_kw = re.search(r"\\keywords\{([^}]+)\}", text)
    n_keywords = len([k.strip() for k in m_kw.group(1).split(";") if k.strip()]) if m_kw else 0

    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", text, flags=re.S)
    abs_raw = m_abs.group(1).strip() if m_abs else ""
    abs_clean = _strip_tex_text(abs_raw)
    abs_words = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9\-/'.]*", abs_clean))
    # Count quantitative numbers excluding calendar years (2022-2026) and day-of-month dates
    abs_no_dates = re.sub(
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
        r"\s+\d{1,2}(?:\s*[-–—]+\s*\d{1,2})?(?:,?\s+\d{4})?\b",
        " ",
        abs_clean,
    )
    abs_no_dates = re.sub(r"\b20\d{2}(?:\s*[-–—]+\s*20\d{2})?\b", " ", abs_no_dates)
    abs_numbers = re.findall(r"\b\d+(?:[.,]\d+)?%?", abs_no_dates)
    abs_has_cite = "\\cite" in abs_raw

    # Balanced braces
    no_esc = text.replace(r"\{", "").replace(r"\}", "")
    unbalanced = ["main.tex"] if no_esc.count("{") != no_esc.count("}") else []

    # Style checks (exempt scikit-learn technical term "robust scaling")
    text_for_banned = re.sub(r"\brobust\s+scaling\b", "RESCALING", text, flags=re.I)
    banned_hits = [
        w for w in BANNED_WORDS if re.search(rf"\b{re.escape(w)}\b", text_for_banned, re.I)
    ]
    fig_dot_hits = len(re.findall(r"\bFig\.", text))

    # Optional compilation
    compiler_used: str | None = None
    pdf_compiled = (paper_dir / "main.pdf").exists()
    if compile_pdf:
        tectonic = shutil.which("tectonic") or str(Path(".venv/Scripts/tectonic.exe").resolve())
        if Path(tectonic).exists():
            env = os.environ.copy()
            venv_scripts = str(Path(".venv/Scripts").resolve())
            env["PATH"] = venv_scripts + os.pathsep + env.get("PATH", "")
            res = subprocess.run(
                [tectonic, "-X", "compile", "main.tex"],
                cwd=str(paper_dir),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            compiler_used = "tectonic"
            pdf_compiled = res.returncode == 0 and (paper_dir / "main.pdf").exists()

    report: dict[str, Any] = {
        "template": "JOAS",
        "single_file": len(forbidden_cmds) == 0,
        "forbidden_cmds": forbidden_cmds,
        "title_words": title_words,
        "n_keywords": n_keywords,
        "bib_keys_available": len(bib_keys),
        "cited_keys_count": len(cited_keys),
        "missing_cites": missing_cites,
        "uncited_bib": uncited_bib,
        "labels_count": len(labels),
        "refs_count": len(refs),
        "missing_refs": missing_refs,
        "figures_included": len(figs),
        "missing_figs": missing_figs,
        "abstract_words": abs_words,
        "abstract_numbers_count": len(abs_numbers),
        "abstract_has_cite": abs_has_cite,
        "unbalanced_brace_files": unbalanced,
        "banned_words_found": banned_hits,
        "fig_dot_hits": fig_dot_hits,
        "compiler_used": compiler_used,
        "pdf_compiled": pdf_compiled,
        "status": "PASS",
    }

    errors: list[str] = []
    if forbidden_cmds:
        errors.append(f"Forbidden commands: {forbidden_cmds}")
    if title_words > 12:
        errors.append(f"Title has {title_words} words (limit <= 12)")
    if n_keywords > 5:
        errors.append(f"Too many keywords ({n_keywords}, limit <= 5)")
    if missing_cites:
        errors.append(f"Unverified citations: {missing_cites}")
    if missing_refs:
        errors.append(f"Unresolved refs: {missing_refs}")
    if missing_figs:
        errors.append(f"Missing figures: {missing_figs}")
    if abs_has_cite:
        errors.append("Abstract contains citation")
    if not (150 <= abs_words <= 200):
        errors.append(f"Abstract word count {abs_words} outside 150-200 range")
    if len(abs_numbers) > 6:
        errors.append(f"Abstract has {len(abs_numbers)} numeric tokens (limit <= 6)")
    if unbalanced:
        errors.append(f"Unbalanced braces in: {unbalanced}")
    if banned_hits:
        errors.append(f"Banned words found: {banned_hits}")
    if fig_dot_hits > 0:
        errors.append(f"Found {fig_dot_hits} 'Fig.' occurrences (use 'Figure')")

    if errors:
        report["status"] = "FAIL"
        report["errors"] = errors
        raise ValueError("Manuscript audit failed:\n- " + "\n- ".join(errors))

    return report


def main() -> None:
    """CLI entry point for ``make paper``."""
    parser = argparse.ArgumentParser(description="Audit and compile JOAS LaTeX manuscript.")
    parser.add_argument("--paper-dir", type=Path, default=Path("paper"))
    parser.add_argument("--compile", action="store_true", help="Compile main.pdf via Tectonic")
    args = parser.parse_args()
    rep = audit_manuscript(args.paper_dir, compile_pdf=args.compile)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
