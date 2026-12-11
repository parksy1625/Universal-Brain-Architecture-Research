import json, time, resource
from pathlib import Path
import mne
import torch
from universal_brain import load_encoder, load_processor

path = mne.datasets.sample.data_path() / "MEG" / "sample" / "sample_audvis_raw.fif"
processor = load_processor("xtiny", device="eeg")
encoder = load_encoder("xtiny", device="eeg")
encoder.eval()
inputs = processor(path, starts=[0, 8, 16], duration=8)
start = time.perf_counter()
with torch.inference_mode():
    tokens = encoder(**inputs)
    embedding = tokens.mean(dim=1)
assert tokens.ndim == 3 and tokens.shape[0] == 3 and tokens.shape[-1] == 128
assert torch.isfinite(tokens).all()
report = {"dataset": "MNE sample", "model": "xtiny", "token_shape": list(tokens.shape), "embedding_shape": list(embedding.shape), "seconds": time.perf_counter()-start, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "cosine_similarity": (torch.nn.functional.normalize(embedding) @ torch.nn.functional.normalize(embedding).T).tolist()}
print(json.dumps(report, indent=2))
Path("phase01b-results.json").write_text(json.dumps(report, indent=2))
