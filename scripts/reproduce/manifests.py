"""Check the published image splits before copying them into a new run."""

from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from false_premise_common import DATASETS, PROJECT_ROOT, _dataset_sha256, load_manifest


REFERENCE = PROJECT_ROOT / "analysis/reference"
SPLITS = {
    9173: ("false_premise_9173", "427c138fa18e6003180097f1d05b34a53a1d3d6b8df6961708661625ecec4391"),
    9174: (
        "false_premise_scale_9174",
        "84ef07d4ebd5af41412e9436ffce09cdc7b5cbe5679f0e6a596b90591adbf539",
    ),
    9175: (
        "false_premise_final_9175",
        "c002ecf4573770f5d1787a3365753e9f61d4c69bbc3b97ff741b157feb88995e",
    ),
}


def reference(seed):
    """Return the original manifest, checking its digest before use."""
    folder, expected = SPLITS[seed]
    path = REFERENCE / folder / "manifest.json"
    if _dataset_sha256(path) != expected:
        raise ValueError(f"Published split checksum mismatch: {path}")
    return path


def check_images(rows):
    """Check image paths once per distinct image before starting a worker."""
    for image in sorted({row["image"] for row in rows}):
        if not (PROJECT_ROOT / image).is_file():
            raise FileNotFoundError(
                f"Missing {image}. Prepare the images with scripts/reproduce/setup_data.py."
            )


def install(source, path):
    """Preserve the exact reference bytes and refuse to replace a different run."""
    if path.exists():
        if _dataset_sha256(path) != _dataset_sha256(source):
            raise ValueError(f"Different split in {path}. Use a separate output directory.")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(source.read_bytes())
    try:
        path.hardlink_to(tmp)
    finally:
        tmp.unlink()
    return path


def prepare_pilot(path):
    """Restore the first study's 64 validation and 250 test images per dataset."""
    source = reference(9173)
    data = load_manifest(source)
    images, pairs = set(), set()
    for dataset in DATASETS:
        for split, count in (("validation", 64), ("test", 250)):
            rows = data["datasets"][dataset][split]
            labels = defaultdict(list)
            for row in rows:
                name = Path(row["image"]).name
                if (
                    name in images
                    or row["pair_id"] in pairs
                    or row["dataset"] != dataset
                    or row["split"] != split
                ):
                    raise ValueError(f"Invalid pair {row['pair_id']} in {dataset}/{split}")
                labels[name].append(row["label"])
                pairs.add(row["pair_id"])
            if len(labels) != count or any(sorted(v) != [0, 1] for v in labels.values()):
                raise ValueError(f"Unexpected image count or labels in {dataset}/{split}")
            images.update(labels)
            check_images(rows)
    return install(source, path)
