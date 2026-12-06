"""Headless GPU smoke test; validation readbacks are explicit."""
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).parent
_dll=os.add_dll_directory(str(ROOT/'ffmpeg-9.1-full_build-shared'/'bin'))
from engine_loader import hdr_engine
from colour import configure, GRADE_DEFAULTS
source=sys.argv[1]
destination=sys.argv[2]
d=hdr_engine.Decoder(source)
configure(d,4)
assert d.next()
print('D-Log M shader compiled',flush=True)
d.start_export(destination,75,-1)
t=time.perf_counter()
for i in range(60):
    if i and not d.next(): break
    d.encode_current()
d.finish_export()
print('EXPORTED',d.export_count,'FPS',round(d.export_count/(time.perf_counter()-t),2),'CPU_READBACKS',d.cpu_readbacks,flush=True)
