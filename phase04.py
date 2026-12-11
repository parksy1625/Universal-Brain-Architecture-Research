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
processor=load_processor(a.size,device="eeg")
weights=[]
activations={}
hooks=[]
def spectrum(x):
    s=torch.linalg.svdvals(x.float())
    e=s.square()
    if e.sum()==0: return {"rank95":0,"rank99":0,"effective_rank":0}
    p=e/e.sum()
    c=p.cumsum(0)
    return {"rank95":min(len(s),int(torch.searchsorted(c,torch.tensor(.95)))+1),"rank99":min(len(s),int(torch.searchsorted(c,torch.tensor(.99)))+1),"effective_rank":float(torch.exp(-(p*p.clamp_min(1e-30).log()).sum()))}
def hook(name):
    def fn(module,inp,out):
        if not isinstance(out,torch.Tensor) or out.ndim<2:return
        x=out.detach().float().reshape(-1,out.shape[-1])
        x=x[::max(1,(len(x)+511)//512)]
        activations[name]=dict(shape=list(out.shape),**spectrum(x-x.mean(0)))
    return fn
with torch.inference_mode():
    for name,m in model.named_modules():
        if isinstance(m,torch.nn.Linear):
            w=m.weight.detach()
            stats=spectrum(w)
            rank=stats["rank95"]
            weights.append(dict(name=name,shape=list(w.shape),parameters=w.numel(),factorized_parameters=rank*sum(w.shape),**stats))
            hooks.append(m.register_forward_hook(hook(name)))
    assert weights,"No linear modules found"
    output=model(**processor(path,starts=[0,8,16],duration=8))
    assert torch.isfinite(output).all()
for h in hooks:h.remove()
assert activations
report=dict(model=a.size,linear_layers=len(weights),linear_parameters=sum(w["parameters"] for w in weights),estimated_factorized_parameters=sum(min(w["parameters"],w["factorized_parameters"]) for w in weights),weights=weights,activations=activations)
Path(f"phase04-{a.size}.json").write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ["weights","activations"]},indent=2))
print(json.dumps(sorted(weights,key=lambda w:w["factorized_parameters"]/w["parameters"])[:10],indent=2))
