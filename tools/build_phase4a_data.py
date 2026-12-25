#!/usr/bin/env python3
"""Build the pinned Phase 4a continual-learning corpus.

Phase 4a needs three real, document-disjoint, non-FineWeb-Edu domains plus a
FineWeb-Edu replay/retain split and a synthetic entity-fact track.  This tool
fetches exactly the bytes it needs (bounded, streaming), writes plain UTF-8
text files and records every pin (repo, config, revision, license, file
sha256, row/byte range) in a manifest.

Sources (all pinned by revision or by file sha256):

``t1.txt``  technical documentation
    ``python/cpython`` at tag ``v3.12.7``, ``Doc/**/*.rst`` (PSF-2.0).
    Files are taken round-robin across ``Doc`` subdirectories so the sample is
    balanced rather than an alphabetical slice of one directory.

``t2.txt``  encyclopedic reference
    ``Salesforce/wikitext`` config ``wikitext-103-raw-v1`` (CC BY-SA 3.0 /
    GFDL), pinned revision; rows sampled from parquet row groups at a fixed
    stride so the sample spans many articles.

``t3.txt``  public-domain prose
    Project Gutenberg plain-text books not used by ``data/wave2_sample``.
    Gutenberg has no VCS revision, so the sha256 of each downloaded file *is*
    the pin (the HTTP ``Last-Modified`` value is recorded too).

``fw_replay.txt`` / ``fw_retain_eval.txt``
    ``HuggingFaceFW/fineweb-edu`` config ``sample-10BT`` at revision
    ``87f09149...``.  Phase 3 consumed ``sample/10BT/000_00000.parquet`` rows
    0-124524, so replay starts at the NEXT shard (``001_00000.parquet``, row 0)
    and retain-eval uses the shard after that (``002_00000.parquet``, row 0).
    Different shards make the two ranges disjoint by construction; the gate
    proves it on bytes.

``synth_train.txt`` / ``synth_fact_eval.txt``
    Delegated to :mod:`tools.make_synth_facts` (deterministic, no network).

The tool never downloads a whole multi-GB parquet shard: remote parquet is
opened through ``HfFileSystem`` (HTTP range reads) and only the row groups
that are needed are decoded.

Usage::

    .venv/bin/python tools/build_phase4a_data.py
    .venv/bin/python tools/build_phase4a_data.py --out data/phase4a

The manifest is written to ``data/phase4a/phase4a_manifest.json`` and, without
the corpus bytes, to ``docs/notes/phase4a-data-manifest.json`` (committed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import time
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_synth_facts  # noqa: E402

# --------------------------------------------------------------------------- #
# Pins
# --------------------------------------------------------------------------- #

FINEweb_REPO = "HuggingFaceFW/fineweb-edu"
FINEweb_CONFIG = "sample-10BT"
FINEweb_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FINEweb_LICENSE = "odc-by"
FINEweb_SHARD_DIR = "sample/10BT"

WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-103-raw-v1"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKITEXT_LICENSE = "cc-by-sa-3.0"
WIKITEXT_FILE = f"{WIKITEXT_CONFIG}/train-00000-of-00002.parquet"

CPYTHON_REPO = "python/cpython"
CPYTHON_TAG = "v3.12.7"
CPYTHON_TARBALL = (
    f"https://codeload.github.com/python/cpython/tar.gz/refs/tags/{CPYTHON_TAG}"
)
CPYTHON_LICENSE = "PSF-2.0"

#: Gutenberg books not present in ``data/wave2_sample`` (that corpus is excluded
#: from Phase 4 on contamination grounds; these are different works).
GUTENBERG_BOOKS = (
    (145, "Middlemarch"),
    (1232, "The Prince"),
    (1400, "Great Expectations"),
    (1497, "The Republic"),
    (2600, "War and Peace"),
    (3207, "Leviathan"),
)
GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"

#: Phase 3 consumed this shard and these rows; recorded here for the
#: disjointness proof so the manifest is self-contained.
PHASE3_SHARD = f"{FINEweb_SHARD_DIR}/000_00000.parquet"
PHASE3_ROWS = [0, 124524]

DEFAULT_BUDGETS = {
    "t1": 2_600_000,
    "t2": 2_500_000,
    "t3": 2_500_000,
    "fw_replay": 3_500_000,
    "fw_retain_eval": 1_800_000,
}

#: Row-group stride for the wikitext sample: read row groups 0, 50, 100, ...
#: so the encyclopedic sample spans many articles instead of one block.
WIKITEXT_ROW_GROUP_STRIDE = 50

_UA = "tmt3-phase4a-builder/1.0 (+local research)"


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_ids(ids: list[str]) -> str:
    return _sha256_bytes("\n".join(ids).encode("utf-8"))


def _http_get(url: str, timeout: float = 120.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return resp.read()


def _http_head(url: str, timeout: float = 60.0) -> dict[str, str]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return {k.lower(): v for k, v in resp.headers.items()}


def _cached_download(url: str, dest: Path, cache: Path) -> tuple[Path, str, dict[str, str]]:
    """Download ``url`` once into ``cache``; return (path, sha256, headers)."""
    cache.mkdir(parents=True, exist_ok=True)
    local = cache / dest.name
    headers = _http_head(url)
    if not local.exists():
        tmp = local.with_suffix(local.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": _UA})
        with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as fh:  # noqa: S310
            shutil.copyfileobj(resp, fh, 1 << 20)
        tmp.replace(local)
    return local, _sha256_file(local), headers


@contextmanager
def _remote_parquet(repo: str, revision: str, path: str) -> Iterator[Any]:
    """Open a dataset parquet file by HTTP range reads (no full download)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    handle = fs.open(f"datasets/{repo}@{revision}/{path}", "rb", block_size=8 << 20)
    try:
        yield pq.ParquetFile(handle)
    finally:
        handle.close()


def _remote_lfs_sha256(repo: str, revision: str, path: str) -> str | None:
    from huggingface_hub import HfApi

    info = HfApi().get_paths_info(repo, [path], repo_type="dataset", revision=revision)[0]
    lfs = getattr(info, "lfs", None)
    return getattr(lfs, "sha256", None) if lfs else None


def _write_text(path: Path, text: str) -> dict[str, Any]:
    data = text.encode("utf-8")
    path.write_bytes(data)
    return {"bytes": len(data), "sha256": _sha256_bytes(data)}


# --------------------------------------------------------------------------- #
# T1 - Python documentation
# --------------------------------------------------------------------------- #


def _cpython_commit_sha(tag_object_sha: str) -> str | None:
    try:
        payload = json.loads(
            _http_get(
                "https://api.github.com/repos/python/cpython/git/tags/"
                + tag_object_sha
            )
        )
        sha = payload.get("object", {}).get("sha")
        return sha if isinstance(sha, str) else None
    except Exception:
        return None


def build_t1(out: Path, cache: Path, budget: int) -> dict[str, Any]:
    ref = json.loads(
        _http_get(
            f"https://api.github.com/repos/{CPYTHON_REPO}/git/ref/tags/{CPYTHON_TAG}"
        )
    )
    tag_object_sha = ref["object"]["sha"]
    commit_sha = _cpython_commit_sha(tag_object_sha) if ref["object"]["type"] == "tag" else tag_object_sha

    tarball, tarball_sha, headers = _cached_download(
        CPYTHON_TARBALL, Path(f"cpython-{CPYTHON_TAG}.tar.gz"), cache
    )

    skip_parts = {"/whatsnew/", "/includes/", "/tools/", "/_static/"}
    skip_names = {"contents.rst", "license.rst", "copyright.rst", "about.rst", "bugs.rst", "download.rst"}

    grouped: dict[str, list[tuple[str, bytes]]] = {}
    with tarfile.open(tarball, "r:gz") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".rst"):
                continue
            parts = member.name.split("/")
            if len(parts) < 3 or parts[1] != "Doc":
                continue
            rel = "/".join(parts[2:])
            if any(s in "/" + rel for s in skip_parts) or rel in skip_names:
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            grouped.setdefault(rel.split("/")[0], []).append(
                (rel, fh.read())
            )

    for files in grouped.values():
        files.sort(key=lambda item: item[0])
    order = sorted(grouped)
    used: list[dict[str, Any]] = []
    chunks: list[str] = []
    total = 0
    depth = 0
    while total < budget:
        progressed = False
        for top in order:
            files = grouped[top]
            if depth >= len(files):
                continue
            progressed = True
            rel, raw = files[depth]
            text = raw.decode("utf-8", errors="replace")
            if total + len(text.encode("utf-8")) + 2 > budget:
                continue
            chunks.append(text)
            total += len(text.encode("utf-8")) + 2
            used.append({"path": f"Doc/{rel}", "bytes": len(text.encode('utf-8'))})
        depth += 1
        if not progressed:
            break

    body = "\n\n".join(chunks) + "\n"
    meta = _write_text(out / "t1.txt", body)
    meta.update(
        {
            "name": "python-docs",
            "domain": "technical documentation",
            "repo_id": CPYTHON_REPO,
            "config": None,
            "revision": commit_sha,
            "tag": CPYTHON_TAG,
            "tag_object_sha": tag_object_sha,
            "license": CPYTHON_LICENSE,
            "source_url": CPYTHON_TARBALL,
            "source_sha256": tarball_sha,
            "source_bytes": tarball.stat().st_size,
            "selection": (
                "Doc/**/*.rst excluding Doc/whatsnew, Doc/includes, Doc/tools, "
                "Doc/_static and top-level legal/contents pages; files taken "
                "round-robin across Doc subdirectories in sorted path order "
                "until the byte budget"
            ),
            "files_used": len(used),
            "files_used_sha256": _sha256_bytes(
                json.dumps(used, sort_keys=True).encode("utf-8")
            ),
            "files": used,
            "budget_bytes": budget,
        }
    )
    return meta


# --------------------------------------------------------------------------- #
# T2 - wikitext-103 (encyclopedic)
# --------------------------------------------------------------------------- #


def _wiki_ok(text: str) -> bool:
    t = text.strip()
    if len(t) < 200:
        return False
    if t.startswith("=") and t.endswith("="):
        return False  # section heading row
    if "@-@" in t:
        return False  # wikitext table/markup artefact
    alpha = sum(1 for ch in t if ch.isalpha())
    return alpha / len(t) >= 0.55


def build_t2(out: Path, budget: int) -> dict[str, Any]:
    chunks: list[str] = []
    total = 0
    rows_seen = 0
    rows_used = 0
    first_row: int | None = None
    last_row: int | None = None
    groups_used: list[int] = []
    with _remote_parquet(WIKITEXT_REPO, WIKITEXT_REVISION, WIKITEXT_FILE) as pf:
        num_rows = pf.metadata.num_rows
        num_groups = pf.metadata.num_row_groups
        row_cursor = 0
        for rg in range(num_groups):
            group_rows = pf.metadata.row_group(rg).num_rows
            if rg % WIKITEXT_ROW_GROUP_STRIDE == 0 and total < budget:
                table = pf.read_row_group(rg, columns=["text"])
                groups_used.append(rg)
                for offset, text in enumerate(table.column("text").to_pylist()):
                    rows_seen += 1
                    if not text or not _wiki_ok(text):
                        continue
                    body = text.strip()
                    encoded = len(body.encode("utf-8"))
                    if total + encoded + 2 > budget:
                        continue
                    chunks.append(body)
                    total += encoded + 2
                    rows_used += 1
                    row_index = row_cursor + offset
                    first_row = row_index if first_row is None else first_row
                    last_row = row_index
            row_cursor += group_rows
    meta = _write_text(out / "t2.txt", "\n\n".join(chunks) + "\n")
    meta.update(
        {
            "name": "wikitext-103-raw",
            "domain": "encyclopedic reference (Wikipedia-derived)",
            "repo_id": WIKITEXT_REPO,
            "config": WIKITEXT_CONFIG,
            "revision": WIKITEXT_REVISION,
            "license": WIKITEXT_LICENSE,
            "source_files": [WIKITEXT_FILE],
            "source_file_sha256": _remote_lfs_sha256(
                WIKITEXT_REPO, WIKITEXT_REVISION, WIKITEXT_FILE
            ),
            "source_rows_total": num_rows,
            "source_row_groups": num_groups,
            "row_group_stride": WIKITEXT_ROW_GROUP_STRIDE,
            "row_groups_read": groups_used,
            "rows_scanned": rows_seen,
            "rows_used": rows_used,
            "row_index_range": [first_row, last_row],
            "selection": (
                "row groups 0, 50, 100, ... read in order; rows in file order; "
                "keep rows >= 200 bytes, >= 55% alphabetic, no '@-@' markup, "
                "not a '= heading =' row; join with '\\n\\n' until the budget"
            ),
            "budget_bytes": budget,
        }
    )
    return meta


# --------------------------------------------------------------------------- #
# T3 - public-domain prose
# --------------------------------------------------------------------------- #


def _strip_gutenberg(text: str) -> str:
    start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK"
    end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"
    start = text.find(start_marker)
    if start >= 0:
        start = text.find("\n", start)
        text = text[start + 1 :] if start >= 0 else text
    end = text.find(end_marker)
    if end >= 0:
        text = text[:end]
    return text.strip("\n")


#: Never append a tiny trailing fragment of a book (e.g. 53 bytes after the
#: budget is nearly full); stop cleanly instead.
MIN_BOOK_BYTES = 2000


def build_t3(out: Path, cache: Path, budget: int) -> dict[str, Any]:
    chunks: list[str] = []
    books: list[dict[str, Any]] = []
    total = 0
    for book_id, title in GUTENBERG_BOOKS:
        if budget - total - 2 < MIN_BOOK_BYTES:
            break
        url = GUTENBERG_URL.format(id=book_id)
        path, sha, headers = _cached_download(
            url, Path(f"pg{book_id}.txt"), cache
        )
        raw = path.read_text(encoding="utf-8", errors="replace")
        body = _strip_gutenberg(raw)
        encoded = body.encode("utf-8")
        take = encoded
        truncated = False
        if total + len(encoded) + 2 > budget:
            cut = budget - total - 2
            window = encoded[:cut].decode("utf-8", errors="ignore")
            cut = window.rfind("\n\n")
            if cut < 0:
                cut = len(window)
            take = window[:cut].encode("utf-8")
            truncated = True
        if len(take) < MIN_BOOK_BYTES:
            break
        chunks.append(take.decode("utf-8"))
        total += len(take) + 2
        books.append(
            {
                "gutenberg_id": book_id,
                "title": title,
                "url": url,
                "sha256": sha,
                "source_bytes": len(encoded),
                "bytes_used": len(take),
                "truncated": truncated,
                "last_modified": headers.get("last-modified"),
            }
        )
    meta = _write_text(out / "t3.txt", "\n\n".join(chunks) + "\n")
    meta.update(
        {
            "name": "gutenberg-prose",
            "domain": "public-domain prose/literature",
            "repo_id": None,
            "config": None,
            "revision": None,
            "license": "public-domain (Project Gutenberg text; PG header/footer stripped)",
            "pinning_note": (
                "Project Gutenberg has no VCS revision; the sha256 of each "
                "downloaded pg<id>.txt file is the pin, recorded with its HTTP "
                "Last-Modified value"
            ),
            "books": books,
            "budget_bytes": budget,
            "min_book_bytes": MIN_BOOK_BYTES,
            "truncation_rule": (
                "a book that does not fit is cut at the last paragraph boundary "
                "within the remaining budget; books that would contribute fewer "
                "than min_book_bytes are skipped and the sample stops"
            ),
        }
    )
    return meta


# --------------------------------------------------------------------------- #
# FineWeb-Edu replay / retain split
# --------------------------------------------------------------------------- #


def _build_fw_shard(
    out: Path, shard: str, budget: int, name: str
) -> dict[str, Any]:
    chunks: list[str] = []
    ids: list[str] = []
    total = 0
    rows_used = 0
    rows_scanned = 0
    with _remote_parquet(FINEweb_REPO, FINEweb_REVISION, shard) as pf:
        num_rows = pf.metadata.num_rows
        stop = False
        for rg in range(pf.metadata.num_row_groups):
            if stop:
                break
            table = pf.read_row_group(rg, columns=["id", "text"])
            for doc_id, text in zip(
                table.column("id").to_pylist(), table.column("text").to_pylist()
            ):
                rows_scanned += 1
                if not text:
                    continue
                encoded = len(text.encode("utf-8"))
                if total + encoded + 2 > budget:
                    stop = True
                    break
                chunks.append(text)
                ids.append(doc_id)
                total += encoded + 2
                rows_used += 1
    meta = _write_text(out / f"{name}.txt", "\n\n".join(chunks) + "\n")
    meta.update(
        {
            "name": name,
            "repo_id": FINEweb_REPO,
            "config": FINEweb_CONFIG,
            "revision": FINEweb_REVISION,
            "license": FINEweb_LICENSE,
            "source_files": [shard],
            "source_file_sha256": _remote_lfs_sha256(
                FINEweb_REPO, FINEweb_REVISION, shard
            ),
            "source_rows_total": num_rows,
            "row_range_used": [0, rows_used - 1],
            "row_range_read": [0, rows_scanned - 1],
            "row_count": rows_used,
            "rows_scanned": rows_scanned,
            "doc_count": len(ids),
            "doc_ids_sha256": _sha256_ids(ids),
            "first_doc_id": ids[0] if ids else None,
            "last_doc_id": ids[-1] if ids else None,
            "selection": (
                "shard rows in file order from row 0; whole documents kept; "
                "documents joined with '\\n\\n' + trailing newline until the "
                "byte budget"
            ),
            "budget_bytes": budget,
        }
    )
    return meta


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #


def _env_versions() -> dict[str, str]:
    import huggingface_hub
    import numpy
    import pyarrow

    return {
        "python": sys.version.split()[0],
        "huggingface_hub": huggingface_hub.__version__,
        "pyarrow": pyarrow.__version__,
        "numpy": numpy.__version__,
    }


DOMAIN_NAMES = ("t1", "t2", "t3", "fw_replay", "fw_retain_eval", "synth")
BUILD_ORDER = ("synth", "t1", "t2", "t3", "fw_replay", "fw_retain_eval")


def _build_domain(
    name: str, out: Path, budgets: dict[str, int], synth_summary: dict[str, Any]
) -> dict[str, Any]:
    if name == "t1":
        return build_t1(out, CACHE, budgets["t1"])
    if name == "t2":
        return build_t2(out, budgets["t2"])
    if name == "t3":
        return build_t3(out, CACHE, budgets["t3"])
    if name == "fw_replay":
        return _build_fw_shard(
            out,
            f"{FINEweb_SHARD_DIR}/001_00000.parquet",
            budgets["fw_replay"],
            "fw_replay",
        )
    if name == "fw_retain_eval":
        return _build_fw_shard(
            out,
            f"{FINEweb_SHARD_DIR}/002_00000.parquet",
            budgets["fw_retain_eval"],
            "fw_retain_eval",
        )
    if name == "synth":
        out_meta = {}
        for fname, key in (
            ("synth_train.txt", "synth_train"),
            ("synth_fact_eval.txt", "synth_fact_eval"),
        ):
            info = synth_summary["files"][fname]
            out_meta[key] = {
                "name": key,
                "file": fname,
                "bytes": info["bytes"],
                "sha256": info["sha256"],
                "lines": info["lines"],
                "generator": "tools/make_synth_facts.py",
                "seed": synth_summary["seed"],
                "license": "generated (repo code); no third-party content",
            }
        return out_meta
    raise ValueError(f"unknown domain {name}")


def _assemble(
    domains: dict[str, Any], budgets: dict[str, int], synth_summary: dict[str, Any]
) -> dict[str, Any]:
    files = {}
    for key, meta in domains.items():
        fname = meta.get("file") or f"{key}.txt"
        files[fname] = {"bytes": meta["bytes"], "sha256": meta["sha256"]}

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "name": "phase4a-dataset",
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "builder": {
            "tool": "tools/build_phase4a_data.py",
            "versions": _env_versions(),
        },
        "budgets_bytes": budgets,
        "files": files,
        "domains": domains,
        "synthetic": synth_summary,
        "disjointness": {
            "phase3_fineweb": {
                "shard": PHASE3_SHARD,
                "rows": PHASE3_ROWS,
                "note": "Phase 3 used rows 0-124524 of shard 000_00000 only",
            },
            "fw_replay": {
                "shard": f"{FINEweb_SHARD_DIR}/001_00000.parquet",
                "rows": domains["fw_replay"]["row_range_used"],
            },
            "fw_retain_eval": {
                "shard": f"{FINEweb_SHARD_DIR}/002_00000.parquet",
                "rows": domains["fw_retain_eval"]["row_range_used"],
            },
            "proof": (
                "replay, retain_eval and Phase 3 use three different parquet "
                "shards, so their row ranges and document id sets are disjoint "
                "by construction; the document-id sha256 values differ and "
                "Gate A1 checks the bytes"
            ),
        },
        "gate_a1": {
            "status": "pending",
            "result_path": "results/phase4a/gate_a1.json",
            "thresholds": {"exact_hits": 0, "ngram_overlap": 0.005, "ngram_size": 32},
        },
        "probes": {
            "eval": "Phase 3 probe dir (bakali1/tmt3-phase3-staging, untouched)",
            "eval_shift": "Phase 3 shift probe dir (untouched)",
            "fw_retain_eval": "data/phase4a/fw_retain_eval.txt",
        },
    }
    return manifest


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

CACHE = Path("/tmp/opencode/phase4a-cache")


def main(argv: list[str] | None = None) -> int:
    global CACHE
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/phase4a")
    parser.add_argument("--manifest", default="data/phase4a/phase4a_manifest.json")
    parser.add_argument(
        "--committed-manifest", default="docs/notes/phase4a-data-manifest.json"
    )
    parser.add_argument("--cache", default=str(CACHE))
    parser.add_argument("--synth-seed", type=int, default=make_synth_facts.DEFAULT_SEED)
    parser.add_argument(
        "--synth-train-per-domain",
        type=int,
        default=make_synth_facts.DEFAULT_TRAIN_PER_DOMAIN,
    )
    parser.add_argument(
        "--synth-eval-facts", type=int, default=make_synth_facts.DEFAULT_EVAL_FACTS
    )
    parser.add_argument(
        "--only",
        default=None,
        help=(
            "comma-separated subset of "
            + ",".join(DOMAIN_NAMES)
            + " to rebuild; other domains are carried over from the existing manifest"
        ),
    )
    for key, value in DEFAULT_BUDGETS.items():
        parser.add_argument(f"--budget-{key.replace('_', '-')}", type=int, default=value)
    args = parser.parse_args(argv)

    CACHE = Path(args.cache)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    budgets = {key: getattr(args, f"budget_{key}") for key in DEFAULT_BUDGETS}

    manifest_path = Path(args.manifest)
    existing: dict[str, Any] | None = None
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))

    if args.only:
        selected = [s.strip() for s in args.only.split(",") if s.strip()]
        unknown = [s for s in selected if s not in DOMAIN_NAMES]
        if unknown:
            parser.error(f"unknown --only domain(s): {unknown}")
    else:
        selected = list(DOMAIN_NAMES)

    if existing is None and set(selected) != set(DOMAIN_NAMES):
        parser.error("--only needs an existing manifest to carry over other domains")

    t0 = time.time()
    domains: dict[str, Any] = dict(existing["domains"]) if existing else {}
    synth_summary: dict[str, Any] = existing["synthetic"] if existing else {}
    if "synth" not in selected and not synth_summary:
        selected = ["synth"] + selected
    for name in BUILD_ORDER:
        if name not in selected:
            continue
        print(f"[build] {name}", file=sys.stderr)
        if name == "synth":
            synth_summary = make_synth_facts.build(
                out,
                seed=args.synth_seed,
                train_per_domain=args.synth_train_per_domain,
                eval_facts=args.synth_eval_facts,
            )
            produced = _build_domain(name, out, budgets, synth_summary)
            domains.update(produced)
        else:
            domains[name] = _build_domain(name, out, budgets, synth_summary)

    manifest = _assemble(domains, budgets, synth_summary)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    committed = Path(args.committed_manifest)
    committed.parent.mkdir(parents=True, exist_ok=True)
    committed.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "manifest": str(manifest_path),
        "rebuilt": selected,
        "files": manifest["files"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
