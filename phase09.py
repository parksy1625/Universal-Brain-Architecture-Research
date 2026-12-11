import json,math
from pathlib import Path
import torch
from torch import nn
torch.manual_seed(42)
torch.set_num_threads(2)
class SRN(nn.Module):
    def __init__(self,d=32,k=4,adaptive=True):
        super().__init__()
        self.k=k
        self.adaptive=adaptive
        self.slots=nn.Parameter(torch.randn(k,d)*.02)
        self.q=nn.Linear(d,d)
        self.key=nn.Linear(d,d)
        self.wx=nn.Linear(d,d)
        self.wh=nn.Linear(d,d)
        self.wo=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
    def forward(self,x):
        h=self.slots.unsqueeze(0).expand(x.shape[0],-1,-1)
        ys=[]
        for t in x.unbind(1):
            g=torch.sigmoid((self.q(t)[:,None,:]*self.key(h)).sum(-1,keepdim=True)/math.sqrt(x.shape[-1])) if self.adaptive else .5
            u=torch.tanh(self.wx(t)[:,None,:]+self.wh(h)+self.slots)
            h=(1-g)*h+g*u
            y=t+self.wo(h.mean(1))
            ys.append(y+self.ff(y))
        return torch.stack(ys,1)

import argparse
p=argparse.ArgumentParser()
p.add_argument("--seed",type=int,default=42)
a=p.parse_args()
torch.manual_seed(a.seed)
def batch(n,g,pairs=4,delay=8):
    keys=torch.rand(n,16,generator=g).argsort(1)[:,:pairs]
    vals=torch.randint(16,(n,pairs),generator=g)
    seq=torch.stack([keys,vals+16],-1).reshape(n,-1)
    idx=torch.randint(pairs,(n,1),generator=g)
    return torch.cat([seq,torch.full((n,delay),32),keys.gather(1,idx)],1),vals.gather(1,idx).squeeze(1)
train=torch.Generator().manual_seed(a.seed)
test=torch.Generator().manual_seed(10000+a.seed)
held=[batch(128,test) for _ in range(8)]
report={}
for adaptive in [True,False]:
    torch.manual_seed(a.seed)
    train.manual_seed(a.seed)
    model=nn.Sequential(nn.Embedding(33,32),SRN(adaptive=adaptive),nn.Linear(32,16))
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    curve=[]
    for step in range(600):
        x,y=batch(64,train)
        loss=nn.functional.cross_entropy(model(x)[:,-1],y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if (step+1)%100==0:
            with torch.no_grad():
                acc=sum(int((model(x)[:,-1].argmax(-1)==y).sum()) for x,y in held)/1024
            curve.append(dict(step=step+1,loss=float(loss.detach()),accuracy=acc))
    report[str(adaptive)]=dict(parameters=sum(p.numel() for p in model.parameters()),curve=curve)
print(json.dumps(report,indent=2))
Path(f"phase09-{a.seed}.json").write_text(json.dumps(report,indent=2))
