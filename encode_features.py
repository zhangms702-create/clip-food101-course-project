"""Cache frozen CLIP image embeddings with restartable batch checkpoints."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import clip
import numpy as np
import openvino as ov
from PIL import Image
import torch
from torch.nn.functional import normalize

from formal_common import CONFIG, FOOD, OUTPUT, PROJECT, PROTOCOL, digest, read_csv, write_json

WEIGHTS = PROJECT / "models" / "ViT-B-32.pt"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def load_model():
    if not WEIGHTS.is_file():
        return clip.load(PROTOCOL["model"], device="cpu", download_root=str(WEIGHTS.parent))
    if digest(WEIGHTS) != PROTOCOL["model_sha256"]:
        raise ValueError("Unexpected CLIP weight checksum")
    return clip.load(str(WEIGHTS), device="cpu")


def encode_prompt_vectors(model, classes, templates):
    """Return one unit-length text embedding per class and prompt template."""
    prompts = [template.format(label=label.replace("_", " ")) for label in classes for template in templates]
    token_batches = clip.tokenize(prompts).split(64)
    with torch.inference_mode():
        embedded = torch.cat([model.encode_text(batch).float() for batch in token_batches])
    return normalize(embedded, dim=-1).reshape(len(classes), len(templates), -1)


def encode_text_prototypes(model, classes):
    """Average normalized prompt vectors, then normalize each class prototype."""
    vectors = {
        group: normalize(encode_prompt_vectors(model, classes, templates).mean(dim=1), dim=-1).numpy()
        for group, templates in PROTOCOL["prompts"].items()
    }
    np.savez(OUTPUT / "text_prototypes.npz", **vectors)


def encode_images(model, preprocess, split, batch_size):
    manifest = OUTPUT / f"features_{split}_manifest.csv"
    rows = read_csv(manifest)
    feature_path = OUTPUT / f"features_{split}.npy"
    progress_path = OUTPUT / f"features_{split}_progress.json"
    signature = f"{digest(CONFIG)}:{digest(manifest)}"
    if progress_path.exists():
        previous = json.loads(progress_path.read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            raise ValueError(f"Protocol or manifest changed for {split}; use a fresh cache")
        start = previous["completed"]
        compute_seconds = previous["encoder_seconds"]
        if start == len(rows):
            print(f"{split}: feature cache complete", flush=True)
            return
        features = np.lib.format.open_memmap(feature_path, mode="r+")
    else:
        start = 0
        compute_seconds = 0.0
        features = np.lib.format.open_memmap(feature_path, mode="w+", dtype=np.float32,
                                            shape=(len(rows), model.visual.output_dim))

    # Convert the same frozen PyTorch visual tower, keeping FP32 on the CPU.
    # Batch dimension is dynamic so the final batch need not be padded.
    with torch.no_grad():
        graph = ov.convert_model(model.visual, example_input=torch.zeros(1, 3, 224, 224),
                                 input=[[-1, 3, 224, 224]])
    encoder = ov.Core().compile_model(
        graph, "CPU", {"INFERENCE_PRECISION_HINT": "f32",
                       "INFERENCE_NUM_THREADS": PROTOCOL["vision_cpu_threads"], "NUM_STREAMS": 1}
    )
    resize, crop, convert_rgb = preprocess.transforms[:3]

    def prepare(row):
        with Image.open(FOOD / "images" / (row["sample_id"] + ".jpg")) as source:
            cropped = convert_rgb(crop(resize(source)))
            pixels = np.asarray(cropped, dtype=np.float32)
        return ((pixels / np.float32(255) - MEAN) / STD).transpose(2, 0, 1)

    start_time = perf_counter()
    with ThreadPoolExecutor(max_workers=4) as executor, torch.inference_mode():
        pending = iter(())
        for offset in range(start, len(rows), batch_size):
            end = min(offset + batch_size, len(rows))
            if offset == start:
                pending = executor.map(prepare, rows[offset:end])
            images = np.stack(list(pending))
            pending = executor.map(prepare, rows[end:end + batch_size])
            begin_encoder = perf_counter()
            vectors = encoder(images)[0]
            vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
            compute_seconds += perf_counter() - begin_encoder
            features[offset:end] = vectors
            if (offset - start) % (batch_size * 12) == 0 or end == len(rows):
                features.flush()
                write_json(progress_path, {"completed": end, "total": len(rows), "signature": signature,
                                           "encoder_seconds": compute_seconds})
                wall = perf_counter() - start_time
                print(f"{split}: {end}/{len(rows)} ({(end - start)/max(wall, 0.001):.1f} img/s)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("splits", nargs="+", choices=["test", "train"])
    args = parser.parse_args()
    threads = PROTOCOL["vision_cpu_threads"]
    torch.set_num_threads(threads)
    model, preprocess = load_model()
    model.eval()
    classes = json.loads((OUTPUT / "classes.json").read_text(encoding="utf-8"))
    if not (OUTPUT / "text_prototypes.npz").exists():
        encode_text_prototypes(model, classes)
    for split in args.splits:
        encode_images(model, preprocess, split, PROTOCOL["vision_batch_size"])


if __name__ == "__main__":
    main()
