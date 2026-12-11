import argparse, json, time, resource, statistics
from pathlib import Path
import mne
import torch
from universal_brain import load_encoder, load_processor

parser = argparse.ArgumentParser()
parser.add_argument("--size", required=True, choices=["xtiny","tiny","small","base"])
args = parser.parse_args()
torch.set_num_threads(2)
path = mne.datasets.sample.data_path() / "MEG" / "sample" / "sample_audvis_raw.fif"
start = time.perf_counter()
processor = load_processor(args.size, device="eeg")
encoder = load_encoder(args.size, device="eeg")
encoder.eval()
load_seconds = time.perf_counter()-start
start = time.perf_counter()
inputs = processor(path, starts=[0,8,16], duration=8)
preprocess_seconds = time.perf_counter()-start
times = []
with torch.inference_mode():
    encoder(**inputs)
    for _ in range(5):
        start = time.perf_counter()
        tokens = encoder(**inputs)
        times.append(time.perf_counter()-start)
assert tokens.ndim == 3 and tokens.shape[0] == 3
assert torch.isfinite(tokens).all()
embedding = tokens.mean(dim=1)
norm = torch.nn.functional.normalize(embedding)
report = dict(model=args.size, parameters=sum(p.numel() for p in encoder.parameters()), token_shape=list(tokens.shape), load_seconds=load_seconds, preprocess_seconds=preprocess_seconds, inference_seconds=times, median_seconds=statistics.median(times), realtime_factor=24/statistics.median(times), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, cosine_similarity=(norm@norm.T).tolist(), threads=2)
print(json.dumps(report,indent=2))
Path(f"phase02-{args.size}.json").write_text(json.dumps(report,indent=2))
