"""Dataset download (network mocked), CLI commands, and an end-to-end SimCLR run on CPU."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

import fscl.data.download as dl
from fscl.cli import main as cli
from fscl.data.splits import MVTEC_CLASS_SPLIT
from tests.conftest import write_image_tree


class _Resp(io.BytesIO):
    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _fake_urlopen(routes: dict[str, bytes], calls: list[str]) -> Any:
    def urlopen(req: Any, timeout: float = 0) -> _Resp:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        calls.append(url)
        for prefix, body in routes.items():
            if url.startswith(prefix):
                return _Resp(body)
        raise AssertionError(f"unexpected URL {url}")

    return urlopen


def test_mvtec_download_filters_defects_pins_revision_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    listing = {
        "sha": "abc123" + "0" * 34,
        "siblings": [
            {"rfilename": "bottle/test/broken_large/000.png", "size": 3},
            {"rfilename": "bottle/test/good/000.png", "size": 3},  # not a defect
            {"rfilename": "bottle/train/good/000.png", "size": 3},  # train split
            {"rfilename": "bottle/ground_truth/broken_large/000_mask.png", "size": 3},
            {"rfilename": "screw/test/thread_top/011.png", "size": 3},
        ],
    }
    calls: list[str] = []
    monkeypatch.setattr(
        dl.urllib.request,
        "urlopen",
        _fake_urlopen(
            {
                "https://huggingface.co/api/": json.dumps(listing).encode(),
                "https://huggingface.co/datasets/": b"png",
            },
            calls,
        ),
    )
    root = tmp_path / "mvtec"
    manifest = dl.download_mvtec_defects(root, revision="pinned-rev", workers=2)
    assert manifest["files"] == 2 and manifest["bytes"] == 6
    assert (root / "bottle/broken_large/000.png").read_bytes() == b"png"
    assert (root / "screw/thread_top/011.png").exists()
    assert not (root / "bottle/good").exists()
    assert "revision/pinned-rev" in calls[0]
    assert all(listing["sha"] in c for c in calls[1:])  # files fetched at the resolved sha
    n = len(calls)
    dl.download_mvtec_defects(root, revision="pinned-rev", workers=2)
    assert len(calls) == n + 1  # second run: listing only, files skipped


def test_fetch_rejects_size_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(dl.urllib.request, "urlopen", _fake_urlopen({"http": b"12345"}, []))
    with pytest.raises(OSError, match="size mismatch"):
        dl._fetch("http://x/y", tmp_path / "f.bin", expected_size=3)
    assert not (tmp_path / "f.bin").exists() and not (tmp_path / "f.bin.part").exists()


def _zip(names: list[str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for n in names:
            zf.writestr(n, b"jpg")
    return buf.getvalue()


def test_neu_download_checks_checksum_and_flattens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    archive = _zip(["NEU-CLS/Crazing_1.jpg", "NEU-CLS/Crazing_2.jpg", "NEU-CLS/Scratches_9.jpg"])
    monkeypatch.setattr(dl.urllib.request, "urlopen", _fake_urlopen({"https://": archive}, []))
    with pytest.raises(OSError, match="checksum"):
        dl.download_neu_cls(tmp_path / "bad")
    monkeypatch.setattr(dl, "NEU_CLS_SHA256", hashlib.sha256(archive).hexdigest())
    manifest = dl.download_neu_cls(tmp_path / "neu")
    assert manifest["files"] == 3
    assert sorted(p.name for p in (tmp_path / "neu/images/crazing").iterdir()) == [
        "Crazing_1.jpg",
        "Crazing_2.jpg",
    ]


@pytest.fixture
def fake_mvtec(tmp_path: Path) -> None:
    layout = {}
    for part, cats in MVTEC_CLASS_SPLIT.items():
        for cat in cats:
            for d in range({"toothbrush": 1, "wood": 4}.get(cat, 3)):
                layout[f"{cat}/defect{d}"] = 12 if part != "base" else 9
    write_image_tree(tmp_path / "data" / "raw" / "mvtec_ad", layout, size=32)


def test_cli_data_stats_and_unknown_command(fake_mvtec: None, capsys: pytest.CaptureFixture):
    cli(["--log-level", "WARNING", "data", "stats", "mvtec_ad"])
    out = json.loads(capsys.readouterr().out)
    assert out["fingerprint"] and sum(out["class_counts"].values()) > 0
    with pytest.raises(SystemExit):
        cli(["no-such-command"])


def test_cli_predict_from_folders(tmp_path: Path, capsys: pytest.CaptureFixture):
    write_image_tree(tmp_path / "support", {"g1/a": 2, "g1/b": 2}, size=32, grouped=False)
    support = next(p for p in (tmp_path / "support").rglob("*") if p.is_dir() and p.name == "a")
    query = next(support.iterdir())
    cli(
        [
            "--log-level",
            "WARNING",
            "predict",
            "--support",
            str(support.parent),
            "--query",
            str(query),
            "--backbone",
            "resnet18_random",
            "--device",
            "cpu",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    (pred,) = out["predictions"]
    assert pred["predicted_class"] in {"a", "b"} and len(pred["scores"]) == 2


@pytest.mark.integration
def test_ssl_run_writes_a_loadable_simclr_backbone(fake_mvtec: None, tmp_path: Path):
    from fscl.config import SSLConfig
    from fscl.experiments.ssl import run_ssl
    from fscl.models.backbones import build_backbone, simclr_checkpoint_path

    rec = run_ssl(SSLConfig(epochs=1, batch_size=16, resolution=32, device="cpu", name="it_ssl"))
    assert rec.status == "finished"
    assert simclr_checkpoint_path().exists()
    bb = build_backbone("resnet18_simclr")  # strict load of the trained weights
    assert bb.feature_dim == 512


def test_normal_sample_uses_train_good_only_and_is_seeded():
    from fscl.data.download import select_normal_files

    files = [f"bottle/train/good/{i:03d}.png" for i in range(20)]
    files += [f"bottle/test/good/{i:03d}.png" for i in range(5)]
    files += [f"bottle/test/broken_large/{i:03d}.png" for i in range(5)]
    files += [f"cable/train/good/{i:03d}.png" for i in range(3)]
    picked = select_normal_files(files, per_product=4)
    assert all("/train/good/" in f for f in picked)
    assert sum(f.startswith("bottle/") for f in picked) == 4
    assert sum(f.startswith("cable/") for f in picked) == 3  # fewer available than asked
    assert picked == select_normal_files(list(reversed(files)), per_product=4)
    assert picked != select_normal_files(files, per_product=4, seed=1)
