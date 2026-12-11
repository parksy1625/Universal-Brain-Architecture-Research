import argparse,json
from pathlib import Path
import tempfile
import numpy as np
import torch,mne
from universal_brain import load_encoder,load_processor
p=argparse.ArgumentParser()
p.add_argument("--size",required=True)
a=p.parse_args()
torch.set_num_threads(2)
rng=np.random.default_rng(42)
path=mne.datasets.sample.data_path()/"MEG"/"sample"/"sample_audvis_raw.fif"
raw=mne.io.read_raw_fif(path,preload=False,verbose=False).pick("eeg").crop(tmin=0,tmax=64).load_data()
data=raw.get_data()
model=load_encoder(a.size,device="eeg").eval()
processor=load_processor(a.size,device="eeg")
starts=list(range(0,64,8))
def encode(x):
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/"test_raw.fif"
        copy=raw.copy()
        copy._data[:]=x
        copy.save(f,overwrite=True,verbose=False)
        with torch.inference_mode():
            z=model(**processor(f,starts=starts,duration=8)).float()
        assert torch.isfinite(z).all()
        return z
base=encode(data)
def compare(z):
    return dict(token_cosine=float(torch.nn.functional.cosine_similarity(base,z,dim=-1).mean()),pooled_cosine=float(torch.nn.functional.cosine_similarity(base.mean(1),z.mean(1),dim=-1).mean()),relative_l2=float((z-base).norm()/base.norm()))
variants={"repeat_control":data.copy(),"time_reverse":data[:,::-1].copy(),"channel_permutation":data[rng.permutation(len(data))],"independent_channel_shift":np.stack([np.roll(x,int(rng.integers(0,len(x)))) for x in data])}
# Shuffle one-second blocks while preserving the sample count.
n=int(round(raw.info["sfreq"]))
blocks=[data[:,i:i+n] for i in range(0,data.shape[1],n)]
variants["block_shuffle"]=np.concatenate([blocks[i] for i in rng.permutation(len(blocks))],axis=1)
report=dict(model=a.size,channels=len(data),sampling_rate=raw.info["sfreq"],shape=list(base.shape),channel_correlation_mean_abs=float(np.abs(np.corrcoef(data)[np.triu_indices(len(data),1)]).mean()),perturbations={k:compare(encode(v)) for k,v in variants.items()})
print(json.dumps(report,indent=2))
Path(f"phase05-{a.size}.json").write_text(json.dumps(report,indent=2))
