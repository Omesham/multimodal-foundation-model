"""Train a byte-level BPE tokenizer from scratch."""

from collections.abc import Iterator
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

from src.utils.config import PROJECT_ROOT, load_config
from src.utils.logger import setup_logging, get_logger

logger = get_logger(__name__)


def training_iterator(config: dict[str, Any], batch_size: int) -> Iterator[list[str]]:
    """Yield batches of training documents and image captions."""

    for modality in ("text", "image"):
        settings = config[modality]
        directory = (PROJECT_ROOT / settings["path"]).resolve()
        manifest_path = PROJECT_ROOT / "manifests" / modality / "train.parquet"

        manifest = pd.read_parquet(manifest_path)
        column = settings["text_column"] if modality == "text" else settings["caption_column"]

        logger.info("Processing %s training samples: %d", modality, len(manifest))

        for filename, group in manifest.groupby("file"):
            # Read only the required text column.
            table = pq.read_table(directory / filename, columns=[column])

            # Select training rows using their original indices.
            indices = group["row_index"].to_numpy()
            selected = table.take(indices)

            for batch in selected.to_batches(max_chunksize=batch_size):
                texts = batch.column(0).to_pylist()
                yield [text for text in texts if text and text.strip()]


def train_tokenizer() -> None:
    """Learn and save a shared vocabulary for text and image captions."""

    dataset_config = load_config("dataset.yaml")
    config = load_config("tokenizer.yaml")["tokenizer"]

    # Initialize an empty BPE vocabulary.
    tokenizer = Tokenizer(models.BPE(unk_token="<UNK>"))

    # Represent text as bytes to support diverse characters.
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    # Configure vocabulary learning.
    trainer = trainers.BpeTrainer(
        vocab_size=config["vocab_size"],
        min_frequency=config["min_frequency"],
        special_tokens=config["special_tokens"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True
    )

    logger.info("Starting BPE tokenizer training.")

    tokenizer.train_from_iterator(
        training_iterator(dataset_config, config["batch_size"]),
        trainer=trainer
    )

    # Save vocabulary and learned merge rules.
    output_path = PROJECT_ROOT / config["output_path"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_path))

    logger.info("Vocabulary size: %d", tokenizer.get_vocab_size())
    logger.info("Tokenizer saved to %s", output_path)


if __name__ == "__main__":
    setup_logging()

    try:
        train_tokenizer()
    except Exception:
        logger.exception("Tokenizer training failed.")
        raise
