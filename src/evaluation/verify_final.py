"""Final project verification: protected baselines, datasets, embeddings, held-out set, locked configuration, credentials.

    uv run python -m src.evaluation.verify_final          # prints a summary, writes results/final/final_verification.json

Read-only: it hashes files, counts log lines and scans for credential-shaped strings (it prints file names and counts, never the matched
text). It never opens a question file and it makes no network call.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path
from typing import Any

from src.evaluation import dataset as ds
from src.evaluation import run_phase13 as rp
from src.evaluation import versioning as ver

ROOT = ds.PROJECT_ROOT
OUT = rp.FINAL_DIR / "final_verification.json"
SNAPSHOT = ds.EVAL_DIR / "phase13_drafts" / "protected_files_phase12_reference.sha256.txt"
ARCHIVE = ds.EVAL_DIR / "archive" / "phase_11_baseline"
KEY_PATTERN = re.compile(r"gsk_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_\-]{30,}|sk-[A-Za-z0-9_\-]{20,}|hf_[A-Za-z0-9]{30,}|"
                         r"(?i:api[_-]?key|secret|token)\s*[=:]\s*[\"']?[A-Za-z0-9_\-]{28,}")
KNOWN_TEST_SENTINELS = {"tests/test_llm_providers.py": "sk-super-secret-key-123"}  # a fake value the tests use to prove keys get scrubbed
SKIP_DIRS = {".venv", ".pytest_cache", "__pycache__", ".git"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_only(path: Path) -> bool:
    return not (path.stat().st_mode & stat.S_IWRITE)


def protected_files() -> dict[str, Any]:
    rows = [l.split(None, 1) for l in SNAPSHOT.read_text(encoding="utf-8").splitlines() if l.strip()]
    bad = [p.strip() for h, p in rows if sha(ROOT / p.strip()).upper() != h.upper()]
    return {"checked": len(rows), "matching": len(rows) - len(bad), "mismatching": bad}


def phase11_archive() -> dict[str, Any]:
    m = json.loads((ARCHIVE / "MANIFEST.json").read_text(encoding="utf-8-sig"))
    bad = []
    for e in m["files"]:
        cands = [ARCHIVE / e["path"], ARCHIVE / "results" / Path(e["path"]).name]
        if not any(c.is_file() and sha(c) == e["sha256"] for c in cands):
            bad.append(e["path"])
    return {"checked": len(m["files"]), "matching": len(m["files"]) - len(bad), "mismatching": bad}


def datasets() -> dict[str, Any]:
    v1, v2, v3 = (ver.dataset_path(v) for v in ("v1", "v2", "v3"))
    manifest_problems = ver.verify_manifest()
    return {"manifest_problems": manifest_problems, "v1_sha256": sha(v1), "v2_sha256": sha(v2), "v3_sha256": sha(v3),
            "v1_equals_phase11_archive": sha(v1) == sha(ARCHIVE / "evaluation_dataset_v1.jsonl"),
            "v2_is_exact_prefix_of_v3": v3.read_bytes().startswith(v2.read_bytes()),
            "v1_v2_v3_start": [sha(v1)[:8], sha(v2)[:8], sha(v3)[:8]]}


def embeddings() -> dict[str, Any]:
    import numpy as np

    base = ROOT / "storage" / "embeddings"
    em = json.loads((base / "embedding_manifest.json").read_text(encoding="utf-8"))
    a = np.load(base / "chunk_embeddings.npy", mmap_mode="r")
    norms = np.linalg.norm(np.asarray(a), axis=1)
    return {"matrix_sha256": sha(base / "chunk_embeddings.npy"), "matrix_matches_manifest": sha(base / "chunk_embeddings.npy") == em["embeddings"]["sha256"],
            "map_sha256": sha(base / "chunk_embedding_map.jsonl"), "map_matches_manifest": sha(base / "chunk_embedding_map.jsonl") == em["mapping"]["sha256"],
            "chunks_sha256": sha(ds.CHUNKS_PATH), "chunks_match_manifest": sha(ds.CHUNKS_PATH) == em["chunks"]["sha256"],
            "manifest_sha256": sha(base / "embedding_manifest.json"), "shape": list(a.shape), "dtype": str(a.dtype),
            "norm_min": round(float(norms.min()), 5), "norm_max": round(float(norms.max()), 5), "model": em.get("model", em.get("embeddings", {}).get("model"))}


def held_out() -> dict[str, Any]:
    return rp.held_out_state()


def locked_configuration() -> dict[str, Any]:
    man = json.loads(rp.LOCKED_MANIFEST.read_text(encoding="utf-8"))
    h = hashlib.sha256(json.dumps(man["configuration"], sort_keys=True).encode("utf-8")).hexdigest()
    run = json.loads((rp.FINAL_DIR / "run_manifest.json").read_text(encoding="utf-8")) if (rp.FINAL_DIR / "run_manifest.json").is_file() else {}
    return {"configuration_sha256": h, "equals_manifest": h == man["configuration_sha256"], "rerank_candidates": man["configuration"]["reranker"]["rerank_candidates"],
            "manifest_read_only": read_only(rp.LOCKED_MANIFEST), "manifest_file_sha256": sha(rp.LOCKED_MANIFEST),
            "final_run_used_same_configuration": run.get("configuration_sha256") == h,
            "copy_in_final_results_identical": (rp.FINAL_DIR / "locked_config_manifest.json").is_file() and sha(rp.FINAL_DIR / "locked_config_manifest.json") == sha(rp.LOCKED_MANIFEST)}


def credentials() -> dict[str, Any]:
    hits: list[str] = []
    scanned = 0
    for dirpath, dirnames, files in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in files:
            p = Path(dirpath) / name
            if p.suffix in (".npy", ".pdf", ".lock", ".pyc") or p.stat().st_size > 30_000_000:
                continue
            scanned += 1
            text = p.read_text(encoding="utf-8", errors="ignore")
            rel = p.relative_to(ROOT).as_posix()
            if p.resolve() == Path(__file__).resolve():  # this file holds the patterns themselves
                continue
            for m in KEY_PATTERN.finditer(text):
                if KNOWN_TEST_SENTINELS.get(rel) and KNOWN_TEST_SENTINELS[rel] in m.group(0):
                    continue
                hits.append(rel)
                break
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    values = {k.strip(): v.strip() for k, _, v in (l.partition("=") for l in example.splitlines() if l and not l.startswith("#") and "=" in l)}
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    return {"files_scanned": scanned, "credential_shaped_files": sorted(set(hits)), "env_file_exists": (ROOT / ".env").exists(),
            "env_example_key_values_empty": all(values.get(k, "") == "" for k in ("GEMINI_API_KEY", "GROQ_API_KEY")),
            "gitignore_ignores_env": ".env" in gi and "!.env.example" in gi, "git_repository": (ROOT / ".git").exists(),
            "api_key_variables_set_in_this_process": sorted(k for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY") if os.environ.get(k)),
            "stored_generation_results": {n: json.loads((ds.EVAL_DIR / "results" / n).read_text(encoding="utf-8")).get("status")
                                          for n in ("generation_results.json", "citation_results.json")}}


def final_results() -> dict[str, Any]:
    man = json.loads((rp.FINAL_DIR / "run_manifest.json").read_text(encoding="utf-8"))
    pairs = {"runs_pool20": rp.FINAL_DIR / "runs" / "runs_pool20.json", "runs_pool50": rp.FINAL_DIR / "runs" / "runs_pool50.json",
             "runs_pool30": rp.FINAL_DIR / "runs" / "runs_pool30.json"}
    return {"run_manifest_input_hashes_match": {k: sha(p) == man["inputs_sha256"][k] for k, p in pairs.items()},
            "stage4_grade_layer_read_only": read_only(ds.EVAL_DIR / "stage4" / "ai_stage4_grades_v3.json"),
            "files": sorted(p.name for p in rp.FINAL_DIR.iterdir())}


def main() -> int:
    out = {"protected_files": protected_files(), "phase11_archive": phase11_archive(), "datasets": datasets(), "embeddings": embeddings(),
           "held_out": held_out(), "locked_configuration": locked_configuration(), "credentials": credentials(), "final_results": final_results()}
    p, a = out["protected_files"], out["phase11_archive"]
    d, e, h, c, k, f = out["datasets"], out["embeddings"], out["held_out"], out["locked_configuration"], out["credentials"], out["final_results"]
    checks = {"protected_files": not p["mismatching"], "phase11_archive": not a["mismatching"],
              "datasets": not d["manifest_problems"] and d["v1_equals_phase11_archive"] and d["v2_is_exact_prefix_of_v3"],
              "embeddings": e["matrix_matches_manifest"] and e["map_matches_manifest"] and e["chunks_match_manifest"] and e["shape"] == [4161, 384],
              "held_out": h["equals_seal_manifest"] and not h["seal_problems"] and h["dataset_read_only"] and h["seal_manifest_read_only"],
              "locked_configuration": c["equals_manifest"] and c["rerank_candidates"] == 20 and c["final_run_used_same_configuration"] and c["copy_in_final_results_identical"],
              "credentials": not k["credential_shaped_files"] and not k["env_file_exists"] and k["env_example_key_values_empty"] and k["gitignore_ignores_env"]
                             and not k["api_key_variables_set_in_this_process"],
              "final_results": all(f["run_manifest_input_hashes_match"].values())}
    out["checks"] = checks
    out["all_passed"] = all(checks.values())
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"checks": checks, "all_passed": out["all_passed"]}, indent=1))
    return 0 if out["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
