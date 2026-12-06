"""Measure hardware decoding only; this does not benchmark grading or display."""
import os
import sys
import time
from pathlib import Path

os.add_dll_directory(str(Path(__file__).parent / 'ffmpeg-9.1-full_build-shared' / 'bin'))
import gpu_decode

source = sys.argv[1]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 300
decoder = gpu_decode.Decoder(source)
start = time.perf_counter()
while decoder.count < limit and decoder.next():
    pass
elapsed = time.perf_counter() - start
print(f'{decoder.count} GPU frames decoded in {elapsed:.2f}s ({decoder.count / elapsed:.1f} fps)')
