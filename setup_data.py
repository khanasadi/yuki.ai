from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterator

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tqdm import tqdm

DATASET_URLS: dict[str, dict[str, str]] = {
    "tinystories": {
        "train": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt",
        "valid": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt",
    },
    "v2": {
        "train": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
        "valid": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
    },
}

SPECIAL_TOKENS = ["<|unk|>", "<|pad|>", "<|bos|>", "<|eos|>"]
STORY_DELIMITER = "<|endoftext|>"


def download_file(
    url: str,
    dest: Path,
    max_retries: int = 5,
    timeout: int = 60,
    max_bytes: int | None = None,
) -> Path:
    """Download a file over HTTP(S) with resume support, retries, and a live progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if max_bytes is None or dest.stat().st_size >= max_bytes:
            print(f"[skip] Already exists: {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
            return dest

    part_path = dest.with_suffix(dest.suffix + ".part")
    if max_bytes is not None and part_path.exists() and part_path.stat().st_size >= max_bytes:
        part_path.replace(dest)
        return dest

    for attempt in range(1, max_retries + 1):
        existing = part_path.stat().st_size if part_path.exists() else 0
        if max_bytes is not None and existing >= max_bytes:
            break

        headers = {"User-Agent": "local-transformer-setup/1.0"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if status == 206 and existing > 0:
                    mode = "ab"
                    content_range = resp.headers.get("Content-Range", "")
                    match = re.search(r"/(\d+)$", content_range)
                    remote_total = int(match.group(1)) if match else None
                    downloaded = existing
                else:
                    mode = "wb"
                    content_len = resp.headers.get("Content-Length")
                    remote_total = int(content_len) if content_len else None
                    downloaded = 0

                target_total = (
                    min(remote_total, max_bytes)
                    if (remote_total is not None and max_bytes is not None)
                    else (max_bytes if max_bytes is not None else remote_total)
                )

                desc = f"Downloading {dest.name}"
                with (
                    open(part_path, mode) as f,
                    tqdm(
                        total=target_total,
                        initial=downloaded,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=desc,
                    ) as pbar,
                ):
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        if max_bytes is not None and downloaded + len(chunk) >= max_bytes:
                            remaining = max_bytes - downloaded
                            if remaining > 0:
                                f.write(chunk[:remaining])
                                pbar.update(remaining)
                                downloaded += remaining
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        pbar.update(len(chunk))

            if remote_total is not None and downloaded < remote_total and max_bytes is None:
                raise IOError(f"Incomplete download: got {downloaded} of {remote_total} bytes")

            part_path.replace(dest)
            print(f"[ok] Saved {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
            return dest

        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, IOError) as exc:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Failed to download {url} after {max_retries} attempts: {exc}"
                ) from exc
            wait = min(2**attempt, 15)
            print(f"[retry {attempt}/{max_retries}] {exc}. Retrying in {wait}s...")
            time.sleep(wait)

    raise RuntimeError(f"Unexpected download failure for {url}")


def iter_clean_stories(
    txt_path: Path,
    max_bytes: int | None = None,
    read_chunk_bytes: int = 4 * 1024 * 1024,
) -> Iterator[str]:
    """Stream stories separated by <|endoftext|> without loading the whole file into RAM."""
    delim = f"\n{STORY_DELIMITER}\n"
    buffer = ""
    bytes_read = 0

    with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
        while True:
            to_read = read_chunk_bytes
            if max_bytes is not None:
                remaining = max_bytes - bytes_read
                if remaining <= 0:
                    break
                to_read = min(to_read, remaining)

            chunk = f.read(to_read)
            if not chunk:
                break
            bytes_read += len(chunk.encode("utf-8", errors="ignore"))
            buffer += chunk

            parts = buffer.split(delim)
            buffer = parts[-1]
            for raw_story in parts[:-1]:
                story = raw_story.strip()
                if story:
                    yield story

    tail = buffer.replace(STORY_DELIMITER, "").strip()
    if tail:
        yield tail


def iter_story_batches(
    txt_path: Path,
    batch_stories: int = 4096,
) -> Iterator[list[str]]:
    """Yield batches of cleaned stories for multi-threaded Rust BPE tokenization."""
    batch: list[str] = []
    for story in iter_clean_stories(txt_path):
        batch.append(story)
        if len(batch) >= batch_stories:
            yield batch
            batch = []
    if batch:
        yield batch


def train_bpe_tokenizer(
    train_txt: Path,
    tokenizer_path: Path,
    vocab_size: int = 4096,
    sample_mb: int = 100,
) -> Tokenizer:
    """Train a custom Byte-Level BPE tokenizer on the downloaded dataset."""
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    max_bytes = sample_mb * 1024 * 1024 if sample_mb > 0 else None

    print(
        f"[tokenizer] Training custom Byte-Level BPE tokenizer "
        f"(vocab_size={vocab_size}, sample={sample_mb} MB)..."
    )
    t0 = time.perf_counter()

    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    def training_chunks() -> Iterator[str]:
        chunk_buf: list[str] = []
        chunk_len = 0
        for story in iter_clean_stories(train_txt, max_bytes=max_bytes):
            chunk_buf.append(story)
            chunk_len += len(story)
            if chunk_len >= 2_000_000:
                yield "\n".join(chunk_buf)
                chunk_buf.clear()
                chunk_len = 0
        if chunk_buf:
            yield "\n".join(chunk_buf)

    tokenizer.train_from_iterator(training_chunks(), trainer=trainer)
    tokenizer.save(str(tokenizer_path))

    elapsed = time.perf_counter() - t0
    actual_vocab = tokenizer.get_vocab_size()
    print(
        f"[ok] Saved BPE tokenizer to {tokenizer_path} "
        f"(vocab={actual_vocab}, {elapsed:.1f}s)"
    )
    return tokenizer


def tokenize_split(
    txt_path: Path,
    out_bin: Path,
    tokenizer: Tokenizer,
    dtype: np.dtype,
    bos_id: int,
    eos_id: int,
) -> tuple[int, int]:
    """Tokenize a story text file into a contiguous binary token array for np.memmap."""
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = out_bin.with_suffix(out_bin.suffix + ".tmp")

    total_tokens = 0
    total_stories = 0
    t0 = time.perf_counter()

    file_mb = txt_path.stat().st_size / (1024 * 1024)
    print(f"[tokenize] Encoding {txt_path.name} ({file_mb:.1f} MB) -> {out_bin.name}...")

    with (
        open(tmp_bin, "wb") as fout,
        tqdm(total=txt_path.stat().st_size, unit="B", unit_scale=True, unit_divisor=1024, desc=out_bin.name) as pbar,
    ):
        for batch in iter_story_batches(txt_path, batch_stories=4096):
            encodings = tokenizer.encode_batch(batch, add_special_tokens=False)
            chunks: list[np.ndarray] = []
            batch_bytes = 0
            for story, enc in zip(batch, encodings):
                ids = enc.ids
                arr = np.empty(len(ids) + 2, dtype=dtype)
                arr[0] = bos_id
                arr[1:-1] = ids
                arr[-1] = eos_id
                chunks.append(arr)
                total_tokens += arr.size
                total_stories += 1
                batch_bytes += len(story.encode("utf-8", errors="ignore"))
            if chunks:
                np.concatenate(chunks).tofile(fout)
            pbar.update(batch_bytes)

    tmp_bin.replace(out_bin)
    elapsed = time.perf_counter() - t0
    print(
        f"[ok] {out_bin.name}: {total_tokens:,} tokens across {total_stories:,} stories "
        f"({out_bin.stat().st_size / (1024 * 1024):.1f} MB, {elapsed:.1f}s)"
    )
    return total_tokens, total_stories


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Download TinyStories, train a custom BPE tokenizer, and build binary datasets."
    )
    parser.add_argument(
        "--variant",
        choices=list(DATASET_URLS.keys()),
        default="tinystories",
        help="Dataset variant: 'tinystories' (original) or 'v2' (TinyStoriesV2-GPT4).",
    )
    parser.add_argument("--vocab-size", type=int, default=4096, help="BPE vocabulary size.")
    parser.add_argument(
        "--tokenizer-sample-mb",
        type=int,
        default=100,
        help="MB of training stories to sample for BPE merges (default: 100).",
    )
    parser.add_argument(
        "--max-train-mb",
        type=int,
        default=None,
        help="Optional cap in MB for train.txt download (downloads full ~1.9 GB by default).",
    )
    parser.add_argument(
        "--force-retrain-tokenizer",
        action="store_true",
        help="Retrain the BPE tokenizer even if tokenizer.json already exists.",
    )
    args = parser.parse_args()

    if args.vocab_size < 256 or args.vocab_size > 65535:
        raise ValueError("vocab-size must be between 256 and 65535 for uint16 storage.")

    os.environ["TOKENIZERS_PARALLELISM"] = "true"

    raw_dir = base_dir / "data" / "raw"
    data_dir = base_dir / "data"
    tok_path = base_dir / "tokenizer" / "tokenizer.json"

    urls = DATASET_URLS[args.variant]
    valid_txt = raw_dir / f"{args.variant}_valid.txt"
    train_txt = raw_dir / f"{args.variant}_train.txt"

    print(f"=== Step 1/3: Downloading {args.variant} dataset ===")
    download_file(urls["valid"], valid_txt)
    download_file(urls["train"], train_txt, max_bytes=args.max_train_mb * 1024 * 1024 if args.max_train_mb else None)

    print("\n=== Step 2/3: Training custom BPE tokenizer ===")
    if tok_path.exists() and not args.force_retrain_tokenizer:
        print(f"[skip] Loading existing tokenizer: {tok_path}")
        tokenizer = Tokenizer.from_file(str(tok_path))
    else:
        tokenizer = train_bpe_tokenizer(
            train_txt=train_txt,
            tokenizer_path=tok_path,
            vocab_size=args.vocab_size,
            sample_mb=args.tokenizer_sample_mb,
        )

    vocab_size = tokenizer.get_vocab_size()
    unk_id = tokenizer.token_to_id("<|unk|>")
    pad_id = tokenizer.token_to_id("<|pad|>")
    bos_id = tokenizer.token_to_id("<|bos|>")
    eos_id = tokenizer.token_to_id("<|eos|>")
    assert None not in (unk_id, pad_id, bos_id, eos_id), "Missing required special tokens."

    dtype = np.dtype(np.uint16)
    dtype_name = "uint16"

    print("\n=== Step 3/3: Pre-tokenizing dataset to memory-mapped binary files ===")
    val_tokens, val_stories = tokenize_split(
        valid_txt, data_dir / "val.bin", tokenizer, dtype, bos_id, eos_id
    )
    train_tokens, train_stories = tokenize_split(
        train_txt, data_dir / "train.bin", tokenizer, dtype, bos_id, eos_id
    )

    meta = {
        "dataset": args.variant,
        "vocab_size": vocab_size,
        "dtype": dtype_name,
        "unk_id": unk_id,
        "pad_id": pad_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "train_tokens": train_tokens,
        "train_stories": train_stories,
        "val_tokens": val_tokens,
        "val_stories": val_stories,
        "tokenizer_path": str(tok_path.relative_to(base_dir)),
    }
    meta_path = data_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Quick round-trip sanity check
    sample = "Once upon a time, a little dog named Max found a shiny red ball."
    encoded = tokenizer.encode(sample).ids
    decoded = tokenizer.decode(encoded, skip_special_tokens=True)
    print("\n=== Setup Complete ===")
    print(f"Metadata:     {meta_path}")
    print(f"Tokenizer:    {tok_path} (vocab={vocab_size})")
    print(f"Train tokens: {train_tokens:,} ({train_stories:,} stories)")
    print(f"Val tokens:   {val_tokens:,} ({val_stories:,} stories)")
    print(f"Sanity check: {encoded[:10]}... -> '{decoded}'")


if __name__ == "__main__":
    main()
