import argparse,json
from pathlib import Path
import torch,mne
from universal_brain import load_encoder,load_processor
p=argparse.ArgumentParser()
p.add_argument("--size",required=True)
a=p.parse_args()
torch.set_num_threads(2)
path=mne.datasets.sample.data_path()/"MEG"/"sample"/"sample_audvis_raw.fif"
model=load_encoder(a.size,device="eeg").eval()
inputs=load_processor(a.size,device="eeg")(path,starts=[24,32],duration=8)
modules=dict(model.named_modules())
targets={n:m for n,m in modules.items() if n.startswith("model.encoder.layers.") and n.endswith((".attention",".feed_forward"))}
assert targets
def run():
    with torch.inference_mode():
        z=model(**inputs).float()
    assert torch.isfinite(z).all()
    return z
base=run()
def metrics(z):
    return dict(relative_l2=float((z-base).norm()/base.norm()),token_cosine=float(torch.nn.functional.cosine_similarity(base,z,dim=-1).mean()))
def zero(m,i,o):
    if not isinstance(o,torch.Tensor):raise TypeError(type(o))
    return torch.zeros_like(o)
results={}
for n,m in targets.items():
    h=m.register_forward_hook(zero)
    try:results[n]=metrics(run())
    finally:h.remove()
for suffix in [".attention",".feed_forward"]:
    hs=[m.register_forward_hook(zero) for n,m in targets.items() if n.endswith(suffix)]
    try:results["all"+suffix]=metrics(run())
    finally:
        for h in hs:h.remove()
report=dict(model=a.size,repeat_control=metrics(run()),ablations=results)
print(json.dumps(report,indent=2))
Path(f"phase07-{a.size}.json").write_text(json.dumps(report,indent=2))
