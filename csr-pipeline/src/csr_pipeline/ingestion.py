"""Input ingestion: unzip + validation of the upload package.

Expected zip layout (case-insensitive folder names, docx only):

    <anything>/
      *Protocol*.docx          <- mandatory, at least one
      *SAP*.docx               <- optional
      tables/   *.docx
      figures/  *.docx
      listings/ *.docx

The Protocol file must contain "Protocol" in its name; the SAP likewise.
TFL folders are optional but validated when present. The zip's folder
structure is preserved in the workspace so TFL files are classified by
their original folder.
"""
from __future__ import annotations

import os
import posixpath
import shutil
import zipfile
from dataclasses import dataclass, field

TFL_CATEGORIES = ("tables", "figures", "listings")
_TFL_ALIASES = {
    "tables": "tables", "table": "tables",
    "figures": "figures", "figure": "figures",
    "listings": "listings", "listing": "listings",
}


@dataclass
class IngestionManifest:
    workspace: str = ""
    protocol_paths: list[str] = field(default_factory=list)
    sap_paths: list[str] = field(default_factory=list)
    tfl_paths: dict[str, list[str]] = field(default_factory=dict)  # category -> paths
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _safe_member(name: str) -> str | None:
    """Normalize a zip member path; reject absolute/traversal paths."""
    name = name.replace("\\", "/")
    if name.startswith("/") or ":" in name.split("/", 1)[0]:
        return None
    parts = []
    for part in name.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            return None
        parts.append(part)
    return "/".join(parts)


def _tfl_category(member_path: str) -> str | None:
    """tables/ figures/ listings/ folder anywhere in the path (not the file
    name itself: 'Protocol tables.docx' at top level is not a TFL folder)."""
    folders = member_path.split("/")[:-1]
    for folder in folders:
        key = folder.strip().lower()
        if key in _TFL_ALIASES:
            return _TFL_ALIASES[key]
    return None


def ingest_zip(zip_path: str, workspace: str) -> IngestionManifest:
    """Extract and validate an input package. Returns a manifest."""
    manifest = IngestionManifest(workspace=workspace)

    if os.path.abspath(workspace) in (os.path.abspath(zip_path),):
        manifest.errors.append("workspace must differ from the zip path")
        return manifest

    if os.path.exists(workspace):
        shutil.rmtree(workspace)
    os.makedirs(workspace, exist_ok=True)

    if not zipfile.is_zipfile(zip_path):
        manifest.errors.append(f"not a zip file: {zip_path}")
        return manifest

    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            safe = _safe_member(info.filename)
            if safe is None:
                manifest.warnings.append(f"skipped unsafe path: {info.filename}")
                continue
            base = posixpath.basename(safe)
            if not base.lower().endswith(".docx") or "~$" in base:
                if base.lower().endswith((".doc", ".pdf", ".txt", ".rtf")):
                    manifest.warnings.append(f"ignored non-docx document: {safe}")
                continue
            target = os.path.join(workspace, *safe.split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)

            category = _tfl_category(safe)
            if category:
                manifest.tfl_paths.setdefault(category, []).append(target)
            elif "protocol" in base.lower():
                manifest.protocol_paths.append(target)
            elif "sap" in base.lower():
                manifest.sap_paths.append(target)
            else:
                manifest.warnings.append(f"unclassified docx (ignored): {base}")

    if not manifest.protocol_paths:
        manifest.errors.append(
            "no Protocol document found: the package must include a .docx "
            "with 'Protocol' in its file name"
        )
    if len(manifest.protocol_paths) > 1:
        manifest.warnings.append(
            "multiple Protocol documents found; all will be indexed: "
            + ", ".join(os.path.basename(p) for p in manifest.protocol_paths)
        )
    for category, paths in manifest.tfl_paths.items():
        if not paths:
            manifest.warnings.append(f"empty TFL folder: {category}")
    return manifest
