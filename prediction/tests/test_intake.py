from zipfile import ZipFile
import pandas as pd
import pytest
from src import intake


def build(folder, kind, version, wrong=False, labels=True):
    frame = pd.DataFrame({k: [1, 2, 2] for k in sorted(intake.REQUIRED[kind])})
    path = folder / f"IA{kind}{version}FL.DTA"
    mapping = {1: "Kerala", 2: "Tamil Nadu"} if version == "74" else {2: "Kerala", 1: "Tamil Nadu"}
    frame.to_stata(path, write_index=False, version=118,
                   value_labels={"v024": mapping} if labels else None)
    out = folder / f"IA{kind}{version}DT.ZIP"
    with ZipFile(out, "w") as z:
        z.write(path, "incorrect.dta" if wrong else path.name)
    path.unlink()
    return out


def test_four_releases(tmp_path, monkeypatch):
    for v in intake.ROUNDS:
        for k in intake.REQUIRED:
            build(tmp_path, k, v)
    monkeypatch.setattr(intake, "NATIONAL", {4: 3, 5: 3})
    monkeypatch.setattr(intake, "benchmarks", lambda: {
        4: {"kerala": 1, "tamil nadu": 2}, 5: {"kerala": 2, "tamil nadu": 1}})
    report = tmp_path / "private.json"
    intake.audit(tmp_path, report)
    assert report.read_text().count("archive_sha256") == 4
    with pytest.raises(ValueError, match="new private"):
        intake.audit(tmp_path, report)


def test_reject_bad_inputs(tmp_path):
    with pytest.raises(ValueError, match="Missing local archives"):
        intake.audit(tmp_path, tmp_path / "report.json")
    for opts,reason in [({"wrong": True}, "Expected exactly"), ({"labels": False}, "labels missing"),
                        ({}, "National IR")]:
        path = build(tmp_path, "IR", "74", **opts)
        with pytest.raises(ValueError, match=reason):
            intake.inspect_file(path, "IR", "74", {"kerala": 1}, tmp_path)


def test_benchmarks():
    assert [sum(x.values()) for x in intake.benchmarks().values()] == [88151, 109236]
