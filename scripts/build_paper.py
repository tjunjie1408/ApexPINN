"""Compile paper/main.tex using native Windows MiKTeX pdflatex + bibtex (no Perl needed)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from apexpinn.cloud.artifacts import digest, digest_text_lf, write_json

LOG_FAILURE_PATTERNS = (
    re.compile(r"^! ", re.MULTILINE),
    re.compile(r"Undefined control sequence", re.IGNORECASE),
    re.compile(r"LaTeX Warning: Reference .* undefined", re.IGNORECASE),
    re.compile(r"LaTeX Warning: Citation .* undefined", re.IGNORECASE),
    re.compile(r"There were undefined references", re.IGNORECASE),
    re.compile(r"There were undefined citations", re.IGNORECASE),
)
BLG_FAILURE_PATTERNS = (
    re.compile(r"error message", re.IGNORECASE),
    re.compile(r"I found no \\bib(data|style) command", re.IGNORECASE),
    re.compile(r"Warning--I didn't find a database entry", re.IGNORECASE),
)


def _run_step(cmd: list[str], cwd: Path, timeout_s: int = 180) -> None:
    completed = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout_s)
    if completed.returncode != 0:
        tail = "\n".join((completed.stdout + "\n" + completed.stderr).splitlines()[-40:])
        raise RuntimeError(f"command {' '.join(cmd)} failed (rc={completed.returncode}):\n{tail}")


def _scan_logs(log_path: Path, blg_path: Path) -> list[str]:
    issues: list[str] = []
    if log_path.is_file():
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        for pat in LOG_FAILURE_PATTERNS:
            for match in pat.finditer(log_text):
                issues.append(f"main.log: {match.group(0)}")
    else:
        issues.append("missing main.log after compilation")

    if blg_path.is_file():
        blg_text = blg_path.read_text(encoding="utf-8", errors="replace")
        for pat in BLG_FAILURE_PATTERNS:
            for match in pat.finditer(blg_text):
                issues.append(f"main.blg: {match.group(0)}")
    else:
        issues.append("missing main.blg after bibtex")
    return issues


def build_paper(paper_dir: Path, *, timeout_s: int = 180) -> dict[str, object]:
    """Run pdflatex -> bibtex -> pdflatex x2 cleanly and verify logs and outputs."""
    tex_file = paper_dir / "main.tex"
    if not tex_file.is_file():
        raise FileNotFoundError(f"missing LaTeX entrypoint: {tex_file}")

    # Clear interrupted SyncTeX lock left by an aborted editor or compiler pass.
    (paper_dir / "main.synctex(busy)").unlink(missing_ok=True)
    pdflatex_cmd = ["pdflatex", "-synctex=1", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    _run_step(pdflatex_cmd, paper_dir, timeout_s=timeout_s)
    _run_step(["bibtex", "main"], paper_dir, timeout_s=timeout_s)
    _run_step(pdflatex_cmd, paper_dir, timeout_s=timeout_s)
    _run_step(pdflatex_cmd, paper_dir, timeout_s=timeout_s)

    log_path = paper_dir / "main.log"
    for _ in range(2):
        if not log_path.is_file():
            break
        if "Label(s) may have changed" not in log_path.read_text(encoding="utf-8", errors="replace"):
            break
        _run_step(pdflatex_cmd, paper_dir, timeout_s=timeout_s)
    blg_path = paper_dir / "main.blg"
    issues = _scan_logs(log_path, blg_path)
    if issues:
        raise RuntimeError("LaTeX log check failed:\n" + "\n".join(issues))

    pdf_path = paper_dir / "main.pdf"
    synctex_path = paper_dir / "main.synctex.gz"
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise RuntimeError(f"missing or empty PDF output: {pdf_path}")

    sources_path = paper_dir / "figures" / "sources.json"
    figures_sources_verified = sources_path.is_file()
    if figures_sources_verified:
        sources_data = json.loads(sources_path.read_text(encoding="utf-8"))
        fig_entries = sources_data.get("figures")
        if not isinstance(fig_entries, dict) or not fig_entries:
            raise RuntimeError(f"missing figures manifest entries in {sources_path}")
        for stem, entry in fig_entries.items():
            if not isinstance(entry, dict) or "pdf" not in entry:
                raise RuntimeError(f"missing pdf SHA-256 entry for {stem} in {sources_path}")
            fig_pdf = paper_dir / "figures" / f"{stem}.pdf"
            if not fig_pdf.is_file():
                raise RuntimeError(f"missing figure PDF referenced in sources.json: {fig_pdf}")
            if digest(fig_pdf) != str(entry["pdf"]):
                raise RuntimeError(f"figure PDF SHA-256 mismatch against sources.json for {fig_pdf.name}")

    version = subprocess.run(["pdflatex", "--version"], capture_output=True, text=True, check=True)
    repo_root = paper_dir.parent
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True)
    git_status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo_root, capture_output=True, text=True
    )
    source_git_commit = (
        git_head.stdout.strip() if git_head.returncode == 0 and git_head.stdout.strip() else "unknown"
    )
    source_git_status_known = git_status.returncode == 0
    source_git_dirty: bool | None = bool(git_status.stdout.strip()) if source_git_status_known else None

    section_tex_files = (
        sorted((paper_dir / "sections").glob("*.tex")) if (paper_dir / "sections").is_dir() else []
    )
    figure_pdf_files = (
        sorted((paper_dir / "figures").glob("*.pdf")) if (paper_dir / "figures").is_dir() else []
    )
    paper_input_candidates = [
        paper_dir / "main.tex",
        paper_dir / "neurips.sty",
        paper_dir / "extra_pkgs.tex",
        paper_dir / "appendix.tex",
        paper_dir / "references.bib",
        *section_tex_files,
        *figure_pdf_files,
        paper_dir / "generated" / "metrics_macros.tex",
        paper_dir / "generated" / "tables.tex",
        paper_dir / "generated" / "provenance.json",
        sources_path,
    ]
    paper_inputs_sha256: dict[str, str] = {}
    for inp in paper_input_candidates:
        if inp.is_file():
            rel_inp = inp.relative_to(repo_root).as_posix() if inp.is_relative_to(repo_root) else inp.name
            paper_inputs_sha256[rel_inp] = (
                digest(inp) if inp.suffix.lower() == ".pdf" else digest_text_lf(inp)
            )
    paper_inputs_digest = hashlib.sha256(
        json.dumps(paper_inputs_sha256, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    rel_pdf_path = (
        pdf_path.relative_to(repo_root).as_posix() if pdf_path.is_relative_to(repo_root) else pdf_path.name
    )
    receipt: dict[str, object] = {
        "schema": "apexpinn.paper_build_receipt/v1",
        "compiler": version.stdout.splitlines()[0].strip() if version.stdout else "pdflatex",
        "pdf_path": rel_pdf_path,
        "pdf_bytes": pdf_path.stat().st_size,
        "pdf_sha256": digest(pdf_path),
        "synctex_present": synctex_path.is_file() and synctex_path.stat().st_size > 0,
        "source_git_commit": source_git_commit,
        "source_git_status_known": source_git_status_known,
        "source_git_dirty": source_git_dirty,
        "figures_sources_verified": figures_sources_verified,
        "paper_inputs_digest": paper_inputs_digest,
        "paper_inputs_sha256": paper_inputs_sha256,
        "unresolved_issues": [],
    }
    generated_dir = paper_dir / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    write_json(generated_dir / "build_receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-dir", type=Path, default=Path("paper"))
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    receipt = build_paper(args.paper_dir.resolve(), timeout_s=args.timeout)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
