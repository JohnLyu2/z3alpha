"""Prepare the paper datasets once, with independent train and test directories."""

import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory, TemporaryFile
from urllib.parse import urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent / "benchmarks"
FASTSMT = "https://files.sri.inf.ethz.ch/data/smt_data.tar.gz"
ZENODO = "https://zenodo.org/records/10607722/files"


def _extract(stream, prefix, destination):
    """Copy only regular SMT files under the expected archive root."""
    with tarfile.open(fileobj=stream, mode="r|*") as archive:
        for entry in archive:
            path = Path(entry.name)
            if not entry.isfile() or path.suffix != ".smt2" or not path.is_relative_to(prefix):
                continue
            if ".." in path.parts:
                raise ValueError(f"Invalid archive path: {path}")
            target = destination / path.relative_to(prefix)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(entry) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)


def _download(url, prefix, destination):
    compressed = urlsplit(url).path.endswith(".zst")
    if compressed and not shutil.which("zstd"):
        raise RuntimeError("Install zstd to prepare SMT-LIB benchmarks")
    print(f"Downloading {url}", flush=True)
    with urlopen(url, timeout=120) as response:
        if not compressed:
            _extract(response, prefix, destination)
            return
        with TemporaryFile(dir=destination.parent) as download:
            shutil.copyfileobj(response, download)
            download.seek(0)
            with subprocess.Popen(["zstd", "-dc"], stdin=download, stdout=subprocess.PIPE) as proc:
                with proc.stdout:
                    _extract(proc.stdout, prefix, destination)
                    while proc.stdout.read(1024 * 1024):
                        pass
                if proc.wait():
                    raise RuntimeError(f"Could not decompress {url}")


def _check(dataset, expected=None):
    splits = []
    for name in ("train", "test"):
        files = list((dataset / name).rglob("*.smt2"))
        if not files or any(not file.is_file() for file in files):
            raise ValueError(f"Missing or incomplete {name} split in {dataset}")
        splits.append({file.resolve() for file in files})
    train, test = splits
    if expected is not None and len(train) != expected:
        raise ValueError(f"Expected {expected} training problems in {dataset}")
    if train & test:
        raise ValueError(f"Training and test splits overlap in {dataset}")
    counts = dataset / "counts.json"
    if counts.exists() and json.loads(counts.read_text()) != [len(train), len(test)]:
        raise ValueError(f"Incomplete benchmark split in {dataset}")
    return len(train), len(test)


def prepare(spec):
    ROOT.mkdir(parents=True, exist_ok=True)
    logic = spec["logic"]
    fast = spec.get("fastsmt")
    dataset = ROOT / "fastsmt_benchmarks" / fast if fast else ROOT / spec.get("family", logic)
    if dataset.exists():
        train, test = _check(dataset, spec.get("train_size"))
        print(f"{dataset}: {train} training, {test} test")
        return dataset

    # Publish only complete downloads. QF_NRA and LassoRanker share the same source.
    source = ROOT / "sources" / ("fastsmt" if fast else logic)
    source.parent.mkdir(exist_ok=True)
    if not source.exists():
        with TemporaryDirectory(dir=source.parent) as tmp:
            extracted = Path(tmp) / "files"
            if fast:
                _download(FASTSMT, "smt_data", extracted)
            else:
                _download(f"{ZENODO}/{logic}.tar.zst?download=1",
                          f"non-incremental/{logic}", extracted)
            if not extracted.is_dir():
                raise ValueError(f"No SMT problems found for {logic}")
            extracted.rename(source)

    dataset.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dataset.parent) as tmp:
        staged = Path(tmp)
        if fast:
            family = source / fast
            train = sorted((family / "train").rglob("*.smt2"))
            valid = sorted((family / "valid").rglob("*.smt2"))
            if not train or not valid:
                raise ValueError(f"Missing FastSMT training or validation files in {family}")
            train += valid
            test = sorted((family / "test").rglob("*.smt2"))
        else:
            files = sorted((source / spec.get("family", "")).rglob("*.smt2"))
            random.Random(42).shuffle(files)
            size = spec["train_size"]
            train, test = files[:size], files[size:]
        for name, files in (("train", train), ("test", test)):
            folder = staged / name
            folder.mkdir(parents=True)
            for i, path in enumerate(files):
                link = folder / (path.name if fast else f"benchmark{i}.smt2")
                link.symlink_to(os.path.relpath(path, dataset / name))
        (staged / "counts.json").write_text(json.dumps([len(train), len(test)]))
        _check(staged, spec.get("train_size"))
        staged.rename(dataset)
    print(f"{dataset}: {len(train)} training, {len(test)} test")
    return dataset
