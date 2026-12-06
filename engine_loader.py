"""Load the latest successful native build, including while an older editor is open."""
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
manifest=ROOT/'native-engine.json'
if manifest.exists():
    path=(ROOT/json.loads(manifest.read_text(encoding='utf-8-sig'))['module']).resolve(strict=True)
    if path.parent!=ROOT/'.native' or path.suffix!='.pyd':
        raise ImportError('Invalid HDR Studio native engine path.')
    spec=importlib.util.spec_from_file_location('hdr_engine_film',path)
    if spec is None or spec.loader is None:raise ImportError('Cannot load the HDR Studio native engine.')
    hdr_engine=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=hdr_engine
    spec.loader.exec_module(hdr_engine)
else:
    import hdr_engine_film as hdr_engine
