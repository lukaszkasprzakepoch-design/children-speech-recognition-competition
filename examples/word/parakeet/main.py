from itertools import islice
import json
import os
from pathlib import Path

from loguru import logger
import torch
from tqdm import tqdm

from lib.parakeet import ParakeetModel


BATCH_SIZE = 64
PROGRESS_STEP_DENOM = 100  # Update progress bar every 1 // PROGRESS_STEP_DENOM


def batched(iterable, n, *, strict=False):
    # batched('ABCDEFG', 3) → ABC DEF G
    if n < 1:
        raise ValueError("n must be at least one")
    iterator = iter(iterable)
    while batch := tuple(islice(iterator, n)):
        if strict and len(batch) != n:
            raise ValueError("batched(): incomplete batch")
        yield batch


def main():
    # Diagnostics
    logger.info("Torch version: {}", torch.__version__)
    logger.info("CUDA available: {}", torch.cuda.is_available())
    logger.info("CUDA device count: {}", torch.cuda.device_count())

    # Load model
    src_root = Path(__file__).parent.resolve()
    model_path = src_root / "parakeet-tdt-0.6b-v2" / "parakeet-tdt-0.6b-v2.nemo"
    logger.info(f"Loading model from: {model_path}")
    model = ParakeetModel.load(model_path)

    # Load manifest and process data
    data_dir = Path("data")
    manifest_path = data_dir / "utterance_metadata.jsonl"
    gorund_truth_labels_to_predict_path = Path("submission") / "groundtruth_labels.jsonl"

    with manifest_path.open("r") as fr:
        items = [json.loads(line) for line in fr]

    # Sort ASCENDING - shortest files first to avoid OOM
    items = [item for item in items if item["audio_duration_sec"] < 30.0]
    items.sort(key=lambda x: x["audio_duration_sec"], reverse=True)
    items = items[:10000]  # Process only first 1000 for faster testing - REMOVE THIS LINE FOR FULL DATASET
    
    with gorund_truth_labels_to_predict_path.open("w") as fw:
        for item in items:
            fw.write(json.dumps(item) + "\n")

    durations = [item["audio_duration_sec"] for item in items]
    logger.info(f"Duration stats: min={min(durations):.1f}s max={max(durations):.1f}s mean={sum(durations)/len(durations):.1f}s")
    logger.info(f"Processing {len(items)} utterances from {manifest_path}")

    step = max(1, len(items) // PROGRESS_STEP_DENOM)

    # Predict
    predictions = {}
    next_log = step
    processed = 0
    logger.info("Starting transcription...")
    with open(os.devnull, "w") as devnull:
        with tqdm(total=len(items), file=devnull) as pbar:
            for batch in batched(items, BATCH_SIZE):
                torch.cuda.empty_cache()  # Clear GPU memory before each batch
                preds = model.predict_batch(
                    # audio_path includes audio/ prefix
                    [data_dir / item["audio_path"] for item in batch],
                    batch_size=len(batch),
                )
                for item, pred in zip(batch, preds):
                    predictions[item["utterance_id"]] = pred
                this_batch_size = len(batch)
                pbar.update(this_batch_size)
                processed += this_batch_size
                while processed >= next_log:
                    logger.info(str(pbar))
                    next_log += step

    logger.success("Transcription complete.")

    # Write submission file
    submission_format_path = data_dir / "submission_format.jsonl"
    submission_path = Path("submission") / "submission.jsonl"
    logger.info(f"Writing submission file to {submission_path}")
    with submission_format_path.open("r") as fr, submission_path.open("w") as fw:
        for line in fr:
            item = json.loads(line)
            utterance_id = item.get("utterance_id")
            
            # Only proceed if the ID exists in our predictions dictionary
            if utterance_id in predictions:
                item["orthographic_text"] = predictions[utterance_id]
                fw.write(json.dumps(item) + "\n")

    logger.success("Done.")

if __name__ == "__main__":
    main()