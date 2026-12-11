import json, time, resource, importlib.metadata
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from pathlib import Path

start = time.perf_counter()
root = Path(snapshot_download("facebook/universal-brain-xtiny"))
files = list(root.rglob("*.safetensors"))
assert files, "No safetensors checkpoint found"
count = 0
for path in files:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)
            assert torch.isfinite(tensor).all(), key
            count += tensor.numel()
report = dict(stage="checkpoint_validation", parameters=count, seconds=time.perf_counter()-start, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, torch=torch.__version__, package=importlib.metadata.version("universal-brain"), inference_verified=False)
print(json.dumps(report, indent=2))
Path("phase01-results.json").write_text(json.dumps(report, indent=2))
