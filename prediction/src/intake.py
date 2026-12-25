"""Verify the four local NFHS Stata archives before constructing cohorts."""
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from .cohort import require

ROUNDS = {"74": 4, "7E": 5}
NATIONAL = {4: 699686, 5: 724115}
COMMON = {"caseid", "v005", "v008", "v021", "v022", "v024"}
REQUIRED = {"IR": COMMON | {"s310", "s311", "v503", "vcal_1", "s234", "v231"},
            "BR": COMMON | {"bidx", "b0", "b3", "b4", "b5", "b6", "b7", "m19"}}


def benchmarks():
    path = Path(__file__).resolve().parents[1] / "audit" / "regions.tsv"
    with path.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    return {r: {v["Label"].casefold(): int(v[f"NFHS{r}_interviewed"]) for v in rows}
            for r in NATIONAL}


def inspect_file(path, kind, version, regions, scratch):
    with path.open("rb") as raw:
        digest = hashlib.file_digest(raw, "sha256").hexdigest()
    expected = f"IA{kind}{version}FL.DTA"
    with ZipFile(path) as archive, tempfile.TemporaryFile(dir=scratch) as tmp:
        members = [m for m in archive.infolist() if m.filename.upper().endswith(".DTA")]
        require(len(members) == 1 and Path(members[0].filename).name.upper() == expected,
                f"Expected exactly one {expected}. Review the release before continuing.")
        member = members[0]
        require(0 < member.file_size < shutil.disk_usage(scratch).free, "Insufficient scratch space")
        # Stream only the expected member. No archive-controlled output paths.
        with archive.open(member) as src:
            shutil.copyfileobj(src, tmp, length=1024 * 1024)
        tmp.seek(0)
        counts = Counter()
        with pd.read_stata(tmp, iterator=True, convert_categoricals=True,
                           columns=["v024"], chunksize=25000) as reader:
            fields = set(reader.variable_labels())
            missing = REQUIRED[kind] - fields
            require(not missing, f"{expected} missing required variables {sorted(missing)}")
            for chunk in reader:
                values = chunk["v024"]
                require(isinstance(values.dtype, pd.CategoricalDtype) and not values.isna().any(),
                        "Regional labels missing. Do not substitute unverified numeric codes.")
                counts.update(values.astype(str).str.strip().str.casefold().value_counts().to_dict())
    selected = {region: counts[region] for region in regions}
    require(all(selected.values()), "Unmatched regional labels. Review v024 dictionary.")
    if kind == "IR":
        require(sum(counts.values()) == NATIONAL[ROUNDS[version]], "National IR total mismatch")
        require(selected == regions, "Regional IR totals mismatch")
    return {"archive_sha256": digest, "member": expected, "records": sum(counts.values()),
            "selected_counts": selected, "variable_count": len(fields)}


def audit(folder, report):
    expected = benchmarks()
    paths = [(folder / f"IA{k}{v}DT.ZIP", k, v) for v in ROUNDS for k in REQUIRED]
    missing = [p.name for p, _, _ in paths if not p.is_file()]
    require(not missing, f"Missing local archives: {', '.join(missing)}")
    require(not report.exists(), "Use a new private report filename")
    records = {p.name: inspect_file(p, k, v, expected[ROUNDS[v]], folder) for p, k, v in paths}
    with report.open("x", encoding="utf8") as out:
        json.dump({"scope": "Archive structure and interview counts only", "files": records},
                  out, indent=2, sort_keys=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("python -m src.intake PRIVATE_ARCHIVE_DIR NEW_PRIVATE_REPORT.json")
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
