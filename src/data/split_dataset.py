"""Create reproducible training, validation and test manifests."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.utils.config import PROJECT_ROOT, load_config
from src.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)


def build_manifest(modality: str, config: dict[str, Any]) -> pd.DataFrame:
    """Collect sample identifiers and original Parquet row locations."""
    settings = config[modality]
    directory = (PROJECT_ROOT / settings["path"]).resolve()
    files = sorted(directory.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(f"No Parquet files found in {directory}")

    columns = ["id"] if modality == "text" else [
        "image_url", settings["caption_column"]
    ]

    records = []

    for file in files:
        # Read metadata columns without loading image bytes.
        frame = pq.read_table(file, columns=columns).to_pandas()
        frame["file"] = file.name
        frame["row_index"] = np.arange(len(frame))
        records.append(frame)

    manifest = pd.concat(records, ignore_index=True)

    if manifest[columns].isna().any().any():
        raise ValueError(f"Missing identifiers or captions in {modality}")

    # Retain distinct captions associated with the same image URL.
    before = len(manifest)
    manifest = manifest.drop_duplicates(subset=columns).copy()

    logger.info("%s duplicate rows removed: %d", modality, before - len(manifest))

    key = "id" if modality == "text" else "image_url"
    manifest = manifest.rename(columns={key: "sample_id"})

    return manifest[["sample_id", "file", "row_index"]]


def split_dataset(modality: str, config: dict[str, Any]) -> None:
    """Assign each unique identifier to exactly one dataset split."""
    manifest = build_manifest(modality, config)
    ratios = config["splits"]
    rng = np.random.default_rng(config["seed"])

    fractions = [ratios[k] for k in ("train", "validation", "test")]

    if not np.isclose(sum(fractions), 1.0) or min(fractions) <= 0:
        raise ValueError("Invalid dataset split ratios.")

    # Shuffle identifiers so related captions remain together.
    identifiers = manifest["sample_id"].unique()
    rng.shuffle(identifiers)

    total = len(identifiers)
    train_end = int(total * ratios["train"])
    val_end = train_end + int(total * ratios["validation"])

    groups = {
        "train": identifiers[:train_end],
        "validation": identifiers[train_end:val_end],
        "test": identifiers[val_end:]
    }

    output_dir = PROJECT_ROOT / "manifests" / modality
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, ids in groups.items():
        subset = manifest[manifest["sample_id"].isin(ids)]
        output_file = output_dir / f"{name}.parquet"

        # Store references to original samples without copying content.
        subset.to_parquet(output_file, index=False, compression="zstd")

        logger.info("%s | %s | %d unique IDs | %d samples",
                    modality, name, len(ids), len(subset))


def main() -> None:
    """Generate split manifests for both datasets."""
    setup_logging()

    try:
        config = load_config("dataset.yaml")

        for modality in ("text", "image"):
            logger.info("Processing %s dataset", modality)
            split_dataset(modality, config)

        logger.info("Dataset splitting completed successfully.")

    except Exception:
        logger.exception("Dataset splitting failed.")
        raise


if __name__ == "__main__":
    main()
