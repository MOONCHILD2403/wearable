"""Measure NTFS allocated bytes for the proposed deletions without deleting files."""
from __future__ import annotations

import csv
import ctypes
import json
from pathlib import Path

RUN = Path(__file__).resolve().parent
SOURCE = Path(r"D:\Datasets\BIDSleep\physionet.org\files\bidsleep-dataset\1.0.1")


def main():
    get_size = ctypes.WinDLL("kernel32", use_last_error=True).GetCompressedFileSizeW
    get_size.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_uint32)]
    get_size.restype = ctypes.c_uint32
    manifest = RUN / "proposed_deletion_manifest.csv"
    rows = list(csv.DictReader(manifest.open(encoding="utf-8", newline="")))
    if rows and "allocated_bytes" in rows[0]:
        raise FileExistsError("NTFS allocation measurements already exist; refusing to overwrite")
    for row in rows:
        path = SOURCE / row["source_relative_path"]
        if not path.is_file() or path.stat().st_nlink != 1:
            raise RuntimeError(f"Proposed source file changed or has another hard link: {path}")
        high = ctypes.c_uint32(0)
        low = get_size(str(path), ctypes.byref(high))
        if low == 0xFFFFFFFF and ctypes.get_last_error():
            raise OSError(ctypes.get_last_error(), f"GetCompressedFileSizeW failed: {path}")
        row["allocated_bytes"] = str((high.value << 32) | low)
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    allocated = sum(int(row["allocated_bytes"]) for row in rows)
    logical = sum(int(row["size_bytes"]) for row in rows)
    plan_path = RUN / "deletion_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if "proposed_delete_allocated_bytes_ntfs" in plan:
        raise FileExistsError("deletion_plan.json already records NTFS allocation; refusing to overwrite")
    import shutil
    usage = shutil.disk_usage(SOURCE)
    plan.update({
        "proposed_delete_logical_bytes": logical,
        "proposed_delete_allocated_bytes_ntfs": allocated,
        "expected_physical_bytes_recovered_if_approved": allocated,
        "allocation_measurement": "GetCompressedFileSizeW per proposed path; no source files are compressed/sparse and all have link count 1; zero byte-identical duplicate groups",
        "free_bytes_before_any_deletion": usage.free,
        "projected_free_bytes_if_all_proposed_paths_were_deleted": usage.free + allocated,
        "deletion_performed": False,
    })
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(json.dumps({"files": len(rows), "logical_bytes": logical, "allocated_bytes": allocated,
                      "free_bytes_now": usage.free, "projected_free_bytes_if_approved": usage.free + allocated,
                      "deleted": False}, indent=2))


if __name__ == "__main__":
    main()
