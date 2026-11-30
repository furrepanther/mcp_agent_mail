from __future__ import annotations

import importlib.util
import io
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "update_sqlite_vendor.py"
SPEC = importlib.util.spec_from_file_location("update_sqlite_vendor", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
vendor_updater = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(vendor_updater)


def _release_zip(*, include_wasm: bool = True, duplicate_js: bool = False) -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("sql-wasm.js", b"js asset")
        if duplicate_js:
            archive.writestr("sql-wasm.js", b"duplicate js")
        if include_wasm:
            archive.writestr("sql-wasm.wasm", b"wasm asset")
        archive.writestr("../outside.txt", b"must not be extracted")
    return stream.getvalue()


def test_release_archive_extracts_only_exact_assets() -> None:
    assets = vendor_updater._extract_assets(_release_zip())
    assert assets == {"sql-wasm.js": b"js asset", "sql-wasm.wasm": b"wasm asset"}


def test_release_archive_rejects_missing_or_duplicate_assets() -> None:
    with pytest.raises(ValueError, match=r"exactly one 'sql-wasm\.wasm'"):
        vendor_updater._extract_assets(_release_zip(include_wasm=False))
    with pytest.warns(UserWarning, match=r"Duplicate name: 'sql-wasm\.js'"):
        duplicate_archive = _release_zip(duplicate_js=True)
    with pytest.raises(ValueError, match=r"exactly one 'sql-wasm\.js'"):
        vendor_updater._extract_assets(duplicate_archive)


def test_release_archive_rejects_non_zip_bytes() -> None:
    with pytest.raises(ValueError, match="not a valid ZIP"):
        vendor_updater._extract_assets(b"not a zip")


@pytest.mark.parametrize("tag", ["1.10.1", "v1.10.1"])
def test_release_tag_normalization(tag: str) -> None:
    assert vendor_updater._normalize_tag(tag) == "v1.10.1"


@pytest.mark.parametrize("tag", ["../v1.10.1", "v1.10.1/extra", "latest"])
def test_release_tag_rejects_path_or_unpinned_values(tag: str) -> None:
    with pytest.raises(ValueError, match=r"Invalid sql\.js release tag"):
        vendor_updater._normalize_tag(tag)


def test_manifest_merge_preserves_other_vendor_entries() -> None:
    existing = {"marked": {"version": "11.0.0", "files": {}}, "sql_js": {"version": "old"}}
    updated = vendor_updater._merge_manifest(
        existing,
        tag="v1.10.1",
        source="https://example.invalid/sqljs-wasm.zip",
        checksums={"sql-wasm.js": "js-hash", "sql-wasm.wasm": "wasm-hash"},
    )
    assert updated["marked"] == existing["marked"]
    assert updated["sql_js"]["version"] == "1.10.1"
    assert updated["sql_js"]["files"]["sql-wasm.wasm"]["sha256"] == "wasm-hash"
