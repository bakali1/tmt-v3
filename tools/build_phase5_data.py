"""Build local T4/T5 and write a text-free provenance and overlap receipt."""

import argparse
import json
from pathlib import Path
import sys
import tarfile
from urllib.request import urlopen
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tmt3.cl import data
from tmt3.cl.multitask_data import SOURCES, overlap_pairs


def build_domain(task, archive):
    spec = SOURCES[task]
    if not archive.exists():
        url = f"https://codeload.github.com/{spec['repo']}/tar.gz/refs/tags/{spec['tag']}"
        with urlopen(url, timeout=180) as response:
            archive.write_bytes(response.read())
    if data.sha256_bytes(archive.read_bytes()) != spec["archive_sha256"]:
        raise ValueError(f"archive mismatch: {archive}")
    docs = {}
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.isfile():
                continue
            path = member.name.split("/", 1)[-1]
            if task == "T4":
                if not (path.startswith("Lib/") and path.endswith(".py")):
                    continue
                if any(p.startswith("test") for p in path.split("/")):
                    continue
                raw = tar.extractfile(member).read()
                doc = b"\n".join(line for line in raw.splitlines() if line.strip())
            else:
                if not (path.startswith("common/main/") and path.endswith(".xml")):
                    continue
                root = ET.fromstring(tar.extractfile(member).read())
                locale = Path(path).stem
                doc = "\n".join(
                    f"{locale}\t{x.tag}\t{x.get('type')}\t{x.text.strip()}"
                    for x in root.findall("./localeDisplayNames/*/*")
                    if x.get("type") and x.text and x.text.strip()
                ).encode()
            if 10000 <= len(doc) <= 50000:
                docs[path] = doc
    paths = sorted(docs, key=lambda p: data.sha256_bytes(p.encode()))
    count = 200 if task == "T4" else 170
    if len(paths) < count:
        raise ValueError(f"too few source files: {len(paths)}")
    # Repeated implementation fragments (e.g. generated tables) must
    # not cross the split. Keep the train prefix fixed and replace whole files.
    n_train = count * 9 // 10
    selected = [docs[p] for p in paths[:n_train]]
    train = data.join_documents(selected)
    for p in paths[n_train:]:
        if not overlap_pairs({"candidate": docs[p]}, {"train": train}):
            selected.append(docs[p])
        if len(selected) == count:
            return data.join_documents(selected)
    raise ValueError(f"too few disjoint files for {task}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    out = args.data / "phase5"
    out.mkdir(exist_ok=True)
    args.cache.mkdir(exist_ok=True, parents=True)
    for name in (*data.REQUIRED_FILES, data.MANIFEST_FILE):
        src = args.data / "phase4a" / name
        dst = out / name
        if not dst.exists():
            dst.symlink_to(src.resolve())
        if dst.read_bytes() != src.read_bytes():
            raise ValueError(f"historical file mismatch: {name}")
    for task in SOURCES:
        raw = build_domain(task, args.cache / f"{task}.tar.gz")
        dst = out / f"{task.lower()}.txt"
        if dst.is_symlink():
            raise ValueError(f"refusing to overwrite symlink {dst}")
        dst.write_bytes(raw)
        print(task, len(raw), flush=True)
    corpus = data.load_corpus(out, n_tasks=5)
    evals = {k: t.eval_bytes for k, t in corpus.tasks.items()}
    evals["FW_RET"] = corpus.fw_retain_bytes
    training = {k: t.train_bytes for k, t in corpus.tasks.items()}
    training.update(FW_replay=corpus.fw_replay_bytes, synth_train=corpus.synth_train_stream)
    failures = overlap_pairs(evals, training)
    windows = {f"{k}.{i}": s for k, blob in evals.items()
               for i, s in enumerate(data._scored_eval_slices(blob, 128000))}
    scored = overlap_pairs(windows, training)
    receipt = {
        "sources": SOURCES,
        "spec_gap": "#89 did not pin T4 or T5 sources. These are implementation choices.",
        "files": corpus.file_info,
        "tasks": {k: dict(t.summary(), eval_sha256=data.sha256_bytes(t.eval_bytes),
                          train_sha256=data.sha256_bytes(t.train_bytes))
                  for k, t in corpus.tasks.items()},
        "guard_82": {"boundary": 128, "interior": 512, "pairs": len(evals)*len(training),
                     "eval": list(evals), "training": list(training),
                     "failed_pairs": failures, "v2_128000_failed_windows": scored},
    }
    manifest = ROOT / "docs/notes/phase5-data-manifest.json"
    manifest.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    if failures or scored:
        raise SystemExit(f"#82 full failures {failures}, v2 failures {scored}")


if __name__ == "__main__":
    main()
