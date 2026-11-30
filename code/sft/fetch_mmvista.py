"""Cache deterministic row groups from the pinned MMVistaReason training parquet."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random

import fsspec
import pyarrow.parquet as parquet

REVISION = "4416f8e6d0bac110c07e8a68036c1cc156904bb1"
URL = f"https://huggingface.co/datasets/OpenDataArena/MMVistaReason-SFT-528K/resolve/{REVISION}/MMVistaReason-SFT-124K.parquet"
SIZE = 25929083730


def fetch(job):
    root, index = job
    output = root / f"vista-{index:03d}.parquet"
    if output.exists():
        return
    with fsspec.filesystem("http").open(URL, size=SIZE, cache_type="none") as remote:
        original = parquet.ParquetFile(remote)
        data = original.read_row_group(index, use_threads=False)
    temporary = output.with_suffix(".part")
    parquet.write_table(data, temporary)
    temporary.replace(output)
    print(output, data.num_rows, flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--groups", type=int, default=10)
    args = parser.parse_args()
    with fsspec.filesystem("http").open(URL, size=SIZE, cache_type="none") as remote:
        count = parquet.ParquetFile(remote).num_row_groups
    groups = random.Random(3407).sample(range(count), args.groups)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, [(args.root, index) for index in groups]))
