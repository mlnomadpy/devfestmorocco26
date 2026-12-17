"""Fetch only the control surfaces and diagnostic masks. Never add these to v1."""

import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prepare import M, fetch

MANIFEST = Path("results/field_inputs.csv")


def main():
    rows = json.loads(
        fetch(
            M + "samples.json",
            "samples.json",
            "dbbbb94cee2ddec28c1eef318733d07df4d59b9cc066e62e6aeef386c1db281d",
        )
    )["samples"]
    known = {}
    if MANIFEST.exists():
        with MANIFEST.open() as f:
            known = {r["asset"]: r["sha256"] for r in csv.DictReader(f)}
    jobs = []
    for r in rows:
        if r["category"]["label"] != "tile":
            continue
        if (r["split"], r["defect"]["label"]) == ("train", "good"):
            jobs.append(("normal", r["filepath"], r["filepath"]))
        if (r["split"], r["defect"]["label"]) == ("test", "crack"):
            jobs.append(
                ("diagnostic_only", r["filepath"], r["defect_mask"]["mask_path"])
            )
    assert len(jobs) == 247

    def read(job):
        key = job[2]
        return (*job, hashlib.sha256(fetch(M + key, key, known.get(key))).hexdigest())

    with ThreadPoolExecutor(6) as pool:
        out = list(pool.map(read, jobs))
    with MANIFEST.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["role", "image", "asset", "sha256"])
        w.writerows(out)


if __name__ == "__main__":
    main()
