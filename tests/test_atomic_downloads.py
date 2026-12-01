"""Downloads must be atomic and never leave half-downloaded files as cached."""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib import request as urllib_request

import pytest

from MolecularDiffusion import assets
from MolecularDiffusion.utils import file as file_utils


def test_utils_download_is_atomic_and_rejects_bad_md5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_retrieve(url, dest):
        Path(dest).write_bytes(b"corrupted-partial-bytes")
        return dest, None

    monkeypatch.setattr(urllib_request, "urlretrieve", fake_retrieve)

    with pytest.raises(RuntimeError, match="MD5 mismatch"):
        file_utils.download(
            "https://example.invalid/model.bin",
            str(tmp_path),
            save_file="model.bin",
            md5="0" * 32,
        )

    # Neither final target nor .part temp file should remain
    assert list(tmp_path.iterdir()) == []


def test_assets_resolve_rejects_truncated_file_and_fetch_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good_bytes = b"verified-checkpoint-bytes"
    good_sha = hashlib.sha256(good_bytes).hexdigest()
    fake_manifest = {
        "hosting": {"private": False},
        "assets": {
            "demo/model": {
                "kind": "checkpoint",
                "host": "models",
                "redistribute": True,
                "files": [
                    {
                        "path": "weights.ckpt",
                        "sha256": good_sha,
                        "size": len(good_bytes),
                    }
                ],
            }
        },
    }
    monkeypatch.setattr(assets, "manifest", lambda: fake_manifest)
    monkeypatch.setattr(assets, "assets_root", lambda: tmp_path)

    # Half-downloaded file must NOT count as cached in resolve()
    asset_dir = tmp_path / "demo" / "model"
    asset_dir.mkdir(parents=True)
    (asset_dir / "weights.ckpt").write_bytes(b"half")
    with pytest.raises(FileNotFoundError):
        assets.resolve("demo/model/weights.ckpt")

    # Failed hash during fetch() must leave no final file or .part
    (asset_dir / "weights.ckpt").unlink()

    def bad_download(url, path, save_file=None, md5=None):
        p = Path(path) / save_file
        p.write_bytes(b"wrong-content-same-length")
        return str(p)

    monkeypatch.setattr(file_utils, "download", bad_download)
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        assets.fetch("demo/model")
    assert not (asset_dir / "weights.ckpt").exists()
    assert not list(asset_dir.glob("*.part"))

    # Good download atomically lands final file and resolve() succeeds
    def good_download(url, path, save_file=None, md5=None):
        p = Path(path) / save_file
        p.write_bytes(good_bytes)
        return str(p)

    monkeypatch.setattr(file_utils, "download", good_download)
    assets.fetch("demo/model")
    assert (asset_dir / "weights.ckpt").read_bytes() == good_bytes
    assert assets.resolve("demo/model/weights.ckpt") == str(asset_dir / "weights.ckpt")


def test_multifile_asset_missing_second_file_is_not_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_manifest = {
        "hosting": {"private": False},
        "assets": {
            "demo/pair": {
                "kind": "checkpoint",
                "host": "models",
                "redistribute": True,
                "files": [
                    {"path": "model.ckpt", "sha256": "a" * 64, "size": 5},
                    {"path": "edm_stat.pkl", "sha256": "b" * 64, "size": 5},
                ],
            }
        },
    }
    monkeypatch.setattr(assets, "manifest", lambda: fake_manifest)
    monkeypatch.setattr(assets, "assets_root", lambda: tmp_path)

    asset_dir = tmp_path / "demo" / "pair"
    asset_dir.mkdir(parents=True)
    (asset_dir / "model.ckpt").write_bytes(b"hello")
    # Second file is missing -> must NOT count as complete!
    with pytest.raises(FileNotFoundError):
        assets.resolve("demo/pair")

    # Once second file lands with right size -> resolves
    (asset_dir / "edm_stat.pkl").write_bytes(b"world")
    assert assets.resolve("demo/pair") == str(asset_dir)
