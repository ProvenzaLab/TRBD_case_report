
from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[2]))
from publication_private_config import resolve as _private_text
import pandas as pd

path_ = _private_text("/mnt/labworlds/Provenza/NBUPipeline/AA002/{{PRIVATE_VALUE_049}}/rawlfp/raw/AA002_{{PRIVATE_VALUE_049}}-{{PRIVATE_VALUE_050}}_timedomain_LFP.parq")

df = pd.read_parquet(path_)
