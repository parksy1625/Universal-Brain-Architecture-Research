import argparse,json,tempfile
from pathlib import Path
import torch,mne,numpy as np
from universal_brain import load_encoder,load_processor
p=argparse.ArgumentParser()
p.add_argument("--size",required=True)
a=p.parse_args()
torch.set_num_threads(2)
path=mne.datasets.sample.data_path()/"MEG"/"sample"/"sample_audvis_raw.fif"
raw=mne.io.read_raw_fif(path,preload=False,verbose=False).pick("eeg").crop(tmin=0,tmax=64).load_data()
model=load_encoder(a.size,device="eeg").eval()
processor=load_processor(a.size,device="eeg")
captures={}
hooks=[]
def hook(name):
    def fn(m,i,o):
        if isinstance(o,torch.Tensor):
            captures[name]=o.detach().float().cpu().clone()
    return fn
for name,m in model.named_modules():
    if name.endswith("tokenizers.eeg.input_proj.module.proj") or ("encoder.layers." in name and name.rsplit(".",1)[-1].isdigit() and name.count(".")==3):
        hooks.append(m.register_forward_hook(hook(name)))
def run(data):
    captures.clear()
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/"test_raw.fif"
        copy=raw.copy()
        copy._data[:]=data
        copy.save(f,overwrite=True,verbose=False)
        with torch.inference_mode():
            out=model(**processor(f,starts=[24,32],duration=8)).float()
    assert torch.isfinite(out).all()
    return dict(captures,output=out)
x=raw.get_data()
assert x.shape[1]/raw.info["sfreq"] > 33
base=run(x)
assert any("input_proj" in k for k in base),list(base)
fs=raw.info["sfreq"]
results={}
for label,channels,start in [("single_channel_early",[0],26),("single_channel_late",[0],30),("all_channels_early",list(range(len(x))),26)]:
    y=x.copy()
    lo,hi=int(start*fs),int((start+0.5)*fs)
    y[channels,lo:hi]=0
    z=run(y)
    rows={}
    for k,b in base.items():
        v=z[k]
        assert b.shape==v.shape
        delta=(v-b).square().sum(-1)
        rows[k]=dict(shape=list(b.shape),relative_l2=float((v-b).norm()/b.norm().clamp_min(1e-12)),affected_fraction=float((delta>delta.max()*0.01).float().mean()) if delta.max()>0 else 0.0)
    results[label]=rows
report=dict(model=a.size,modules=list(base),perturbations=results)
print(json.dumps(report,indent=2))
Path(f"phase06-{a.size}.json").write_text(json.dumps(report,indent=2))
