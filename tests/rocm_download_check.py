"""Checks that copies from the card to system memory survive swapping.

python tests/rocm_download_check.py [SECONDS]

For copies above 64 KiB ROCm maps the program's own memory into the card. On the tested kernel the pages the
card writes are not marked as changed. If such a page still has a copy in the swap file, the kernel may drop
it and bring the old content back later: no error, just old data in the middle of a result. This test moves a
buffer to swap, reads it back, copies into it from the card, moves it to swap again and compares.
GPU_PINNED_MIN_XFER_SIZE (set in env_rocm.sh) makes ROCm copy through its own buffer instead.
Needs swap space, no weights, and writes about a gigabyte to the swap file.
"""
import mmap
import os
import sys
import time

import numpy as np
import torch

PAGE, PAGEOUT, SIZE, OLD = 4096, 21, 388 * 4096, 0xEE


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 5
    with open("/proc/meminfo") as f:
        if not any(line.startswith("SwapTotal") and int(line.split()[1]) for line in f):
            print("SKIPPED: no swap space, so pages cannot be lost this way")
            return 0
    rng, host, card = np.random.default_rng(0), [], []
    pinned = torch.empty(SIZE, dtype=torch.uint8, pin_memory=True)  # driver memory: never swapped
    for _ in range(4):
        pinned.numpy()[:] = rng.integers(1, 200, SIZE, dtype=np.uint8)
        host.append(pinned.numpy().copy())
        card.append(pinned.to("cuda"))
    total = 0
    for map_first in (False, True):
        area = mmap.mmap(-1, SIZE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        buffer = np.frombuffer(area, dtype=np.uint8)
        tensor = torch.from_numpy(buffer)
        copies = wrong = lost = 0
        end = time.time() + seconds
        while time.time() < end and copies < 400:
            k = copies % 4
            if map_first:
                tensor.copy_(card[k - 1])
            buffer[:] = OLD
            area.madvise(PAGEOUT)
            buffer[::PAGE].sum()
            tensor.copy_(card[k])
            area.madvise(PAGEOUT)
            pages = int((buffer != host[k]).reshape(-1, PAGE).any(1).sum())
            copies, wrong, lost = copies + 1, wrong + (pages > 0), lost + pages
        print(f"{'mapped before' if map_first else 'new buffer':14s} {copies} copies, {wrong} wrong, {lost} pages with old data")
        total += wrong
        del tensor, buffer
    print(torch.cuda.get_device_name(0), "ALL OK" if not total else
          "FAILED: results can silently contain old data. Set GPU_PINNED_MIN_XFER_SIZE=1048576 before starting Python.")
    return total > 0


if __name__ == "__main__":
    sys.exit(main())
