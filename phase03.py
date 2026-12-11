import argparse, json
from pathlib import Path
import mne
import torch
from universal_brain import load_encoder, load_processor
p=argparse.ArgumentParser()
p.add_argument("--size", required=True, choices=["xtiny","tiny","small","base"])
a=p.parse_args()
torch.set_num_threads(2)
path=mne.datasets.sample.data_path()/"MEG"/"sample"/"sample_audvis_raw.fif"
processor=load_processor(a.size,device="eeg")
encoder=load_encoder(a.size,device="eeg").eval()
with torch.inference_mode():
    tokens=encoder(**processor(path,starts=list(range(0,64,8)),duration=8)).float()
assert torch.isfinite(tokens).all()
x=tokens.flatten(0,1)
x=x-x.mean(0)
s=torch.linalg.svdvals(x)
energy=s.square()
assert energy.sum()>0
prob=energy/energy.sum()
cum=prob.cumsum(0)
effective_rank=float(torch.exp(-(prob*prob.clamp_min(1e-30).log()).sum()))
ranks={str(q):int(torch.searchsorted(cum,torch.tensor(q)).item()+1) for q in [0.9,0.95,0.99]}
pooled=tokens.mean(1)
def cosine(z):
    z=torch.nn.functional.normalize(z)
    return float((z@z.T)[~torch.eye(len(z),dtype=torch.bool)].mean())
report=dict(model=a.size,shape=list(tokens.shape),effective_rank=effective_rank,variance_ranks=ranks,raw_mean_cosine=cosine(pooled),centered_mean_cosine=cosine(pooled-pooled.mean(0)),retained_energy={str(k):float(cum[min(k,len(cum))-1]) for k in [8,16,32,64,128,256]},singular_values=s.tolist())
print(json.dumps({k:v for k,v in report.items() if k!="singular_values"},indent=2))
Path(f"phase03-{a.size}.json").write_text(json.dumps(report,indent=2))
