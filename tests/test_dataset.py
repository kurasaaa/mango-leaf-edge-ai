import logging

import cv2
import numpy as np
import pytest

from src import dataset as ds
from src.imaging import ImageReadError, preprocess_for_model, read_image


def _img(path, color=(0, 128, 0)):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = np.zeros((40, 50, 3), np.uint8)
    im[:] = color
    cv2.imwrite(str(path), im)


def test_capture_identity_normalises_copies():
    a, ta = ds.capture_identity("IMG_20211011_153027 - Copy (Custom).jpg")
    b, _ = ds.capture_identity("20211011_153027 (Custom) (Custom).jpg")
    c, _ = ds.capture_identity("IMG_20211106_120700_1 (Custom).jpg")
    d, _ = ds.capture_identity("20211129_161600 (Custom)(1).jpg")
    assert a == b == "20211011_153027"
    assert c == "20211106_120700"
    assert d == "20211129_161600"
    assert ta is not None and ta.year == 2021


def test_class_discovery_flat_and_nested(tmp_path):
    root = tmp_path / "some dataset" / "inner"
    _img(root / "Healthy" / "a.jpg")
    _img(root / "Healthy" / "b.png")
    _img(root / "Sick Leaf" / "c.jpg")
    (root / "notes.csv").write_text("x")
    found_root, recs, other = ds.discover(tmp_path)
    assert {r.label for r in recs} == {"Healthy", "Sick Leaf"}
    assert len(recs) == 3
    assert any(p.name == "notes.csv" for p in other)
    assert all(r.existing_split is None for r in recs)


def test_discovery_recognises_existing_splits(tmp_path):
    _img(tmp_path / "train" / "A" / "1.jpg")
    _img(tmp_path / "test" / "A" / "2.jpg")
    _img(tmp_path / "validation" / "B" / "3.jpg")
    _, recs, _ = ds.discover(tmp_path)
    assert {r.existing_split for r in recs} == {"train", "test", "val"}
    assert {r.label for r in recs} == {"A", "B"}


def test_discover_empty_raises(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ds.DatasetError):
        ds.discover(tmp_path / "empty")


def test_corrupt_image_is_reported_not_silent(tmp_path, caplog):
    good = tmp_path / "A" / "good.jpg"
    _img(good)
    bad = tmp_path / "A" / "bad.jpg"
    bad.write_bytes(b"\xff\xd8 not a jpeg")
    with pytest.raises(ImageReadError):
        read_image(bad)
    rows = [{"abs_path": good, "class_index": 0, "path": "good"}, {"abs_path": bad, "class_index": 0, "path": "bad"}]
    with caplog.at_level(logging.ERROR):
        x, y, paths = ds.load_arrays(rows, 32)
    assert x.shape == (1, 32, 32, 3) and paths == ["good"]
    assert "bad" in caplog.text


def test_group_aware_split_has_no_leakage_and_is_stratified():
    recs = []
    for c in ("A", "B"):
        for i in range(100):
            r = ds.ImageRecord(path=ds.config.PROJECT_ROOT / f"{c}/{i}.jpg", label=c, capture_id=f"{c}{i // 2}")
            recs.append(r)
    info = ds.assign_groups(recs, [])
    assert info["n_groups"] == 100  # pairs share a capture id
    splits = ds.split_groups(recs, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=1)
    seen = {}
    for s, rs in splits.items():
        for r in rs:
            assert seen.setdefault(r.group, s) == s, "group leaked across splits"
    for s, frac in (("train", 0.7), ("val", 0.15), ("test", 0.15)):
        for c in ("A", "B"):
            n = sum(r.label == c for r in splits[s])
            assert abs(n - frac * 100) <= 4
    # deterministic
    again = ds.split_groups(recs, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=1)
    assert [r.rel() for r in again["test"]] == [r.rel() for r in splits["test"]]


def test_duplicate_pairs_are_grouped():
    recs = [ds.ImageRecord(path=ds.config.PROJECT_ROOT / f"A/{i}.jpg", label="A", capture_id=str(i)) for i in range(4)]
    info = ds.assign_groups(recs, [(recs[0].rel(), recs[3].rel())])
    assert recs[0].group == recs[3].group and info["n_groups"] == 3


def test_label_mapping_roundtrip(tmp_path):
    p = tmp_path / "labels.json"
    p.write_text('{"classes": ["Anthracnose", "Healthy"]}')
    assert ds.load_labels(p) == ["Anthracnose", "Healthy"]
    with pytest.raises(ds.DatasetError):
        ds.load_labels(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ds.DatasetError):
        ds.load_labels(bad)


def test_real_split_manifests_have_no_group_overlap():
    try:
        splits = {s: ds.read_manifest(s) for s in ds.SPLITS}
    except ds.DatasetError:
        pytest.skip("splits not created")
    groups = {s: {r["group"] for r in rows} for s, rows in splits.items()}
    files = {s: {r["path"] for r in rows} for s, rows in splits.items()}
    assert not (groups["train"] & groups["test"]) and not (groups["train"] & groups["val"]) and not (groups["val"] & groups["test"])
    assert not (files["train"] & files["test"])
    labels = ds.load_labels()
    for rows in splits.values():
        for r in rows[:50]:
            assert labels[r["class_index"]] == r["label"]


def test_preprocess_shape_and_range():
    img = np.random.default_rng(0).integers(0, 255, (300, 200, 3), dtype=np.uint8)
    x = preprocess_for_model(img, 224)
    assert x.shape == (224, 224, 3) and x.dtype == np.float32 and 0 <= x.min() and x.max() <= 255


def test_unsupported_format_and_bad_bytes(tmp_path):
    p = tmp_path / "file.txt"
    p.write_text("hello")
    with pytest.raises(ImageReadError, match="Unsupported"):
        read_image(p)
    with pytest.raises(ImageReadError):
        read_image(b"garbage bytes")
    with pytest.raises(ImageReadError):
        read_image(tmp_path / "missing.jpg")
