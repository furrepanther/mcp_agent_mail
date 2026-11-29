from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

RELEASE_TEMPLATE = "https://github.com/sql-js/sql.js/releases/download/{tag}/sqljs-wasm.zip"
DEFAULT_TAG = "v1.10.1"
FILES = ("sql-wasm.js", "sql-wasm.wasm")
MAX_RELEASE_BYTES = 16 * 1024 * 1024
MAX_ASSET_BYTES = 8 * 1024 * 1024

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
VENDOR_DIR = REPO_ROOT / "src" / "mcp_agent_mail" / "viewer_assets" / "vendor"
MANIFEST_PATH = REPO_ROOT / "src" / "mcp_agent_mail" / "viewer_assets" / "vendor_manifest.json"


def _normalize_tag(tag: str) -> str:
    normalized = tag if tag.startswith("v") else f"v{tag}"
    if not re.fullmatch(r"v\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?", normalized):
        raise ValueError(f"Invalid sql.js release tag: {tag!r}")
    return normalized


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "mcp-agent-mail-vendor-updater"})
    with urllib.request.urlopen(request, timeout=30) as response:
        data = response.read(MAX_RELEASE_BYTES + 1)
    if len(data) > MAX_RELEASE_BYTES:
        raise ValueError(f"sql.js release archive exceeds {MAX_RELEASE_BYTES} bytes")
    return data


def _extract_assets(archive_data: bytes) -> dict[str, bytes]:
    """Read only the two expected root entries; never extract arbitrary archive paths."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(archive_data))
    except zipfile.BadZipFile as exc:
        raise ValueError("Downloaded sql.js release is not a valid ZIP archive") from exc

    with archive:
        names = archive.namelist()
        assets: dict[str, bytes] = {}
        for name in FILES:
            matches = [entry for entry in names if entry == name]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {name!r} entry in sql.js release archive")
            info = archive.getinfo(name)
            if info.file_size > MAX_ASSET_BYTES:
                raise ValueError(f"sql.js release asset {name!r} exceeds {MAX_ASSET_BYTES} bytes")
            assets[name] = archive.read(info)
        return assets


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _merge_manifest(
    manifest: dict[str, Any], *, tag: str, source: str, checksums: dict[str, str]
) -> dict[str, Any]:
    updated = dict(manifest)
    updated["sql_js"] = {
        "version": tag.removeprefix("v"),
        "source": source,
        "files": {name: {"sha256": digest} for name, digest in checksums.items()},
    }
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(description="Update sql.js vendor assets with pinned checksums.")
    parser.add_argument("tag", nargs="?", default=DEFAULT_TAG, help="sql.js release tag (e.g. v1.10.1)")
    parser.add_argument("--dry-run", action="store_true", help="Download assets and print checksums without writing.")
    args = parser.parse_args()

    try:
        tag = _normalize_tag(args.tag)
    except ValueError as exc:
        parser.error(str(exc))
    source = RELEASE_TEMPLATE.format(tag=tag)

    # Stage beside the destination so os.replace stays atomic on mounted WSL filesystems.
    tmp_dir = Path(tempfile.mkdtemp(prefix=".sqljs-assets-", dir=VENDOR_DIR.parent))
    try:
        print(f"Downloading {source}")
        assets = _extract_assets(_download(source))
        checksums = {name: _sha256(data) for name, data in assets.items()}

        print("\nChecksums:")
        for name, digest in checksums.items():
            print(f"  {name}: {digest}")
        if args.dry_run:
            return 0

        existing_manifest: dict[str, Any] = {}
        if MANIFEST_PATH.exists():
            loaded = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("Viewer vendor manifest must contain a JSON object")
            existing_manifest = loaded
        updated_manifest = _merge_manifest(existing_manifest, tag=tag, source=source, checksums=checksums)
        staged_manifest = tmp_dir / "vendor_manifest.json"
        staged_manifest.write_text(json.dumps(updated_manifest, indent=2) + "\n", encoding="utf-8")

        for name, data in assets.items():
            staged_path = tmp_dir / name
            staged_path.write_bytes(data)

        VENDOR_DIR.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            os.replace(tmp_dir / name, VENDOR_DIR / name)
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staged_manifest, MANIFEST_PATH)
        print(f"Updated vendor assets and preserved manifest entries at {MANIFEST_PATH}")
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
