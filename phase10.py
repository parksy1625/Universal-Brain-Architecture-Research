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

import time
class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(33,32)
        self.pos=nn.Embedding(128,32)
        self.layer=nn.TransformerEncoderLayer(32,4,96,dropout=0,batch_first=True,norm_first=True)
        self.head=nn.Linear(32,16)
    def forward(self,x):
        n=x.shape[1]
        z=self.emb(x)+self.pos(torch.arange(n,device=x.device))
        return self.head(self.layer(z,src_mask=torch.ones(n,n,dtype=torch.bool,device=x.device).triu(1)))
report={}
for name in ["srn","transformer"]:
    torch.manual_seed(a.seed)
    train.manual_seed(a.seed)
    model=nn.Sequential(nn.Embedding(33,32),SRN(),nn.Linear(32,16)) if name=="srn" else Transformer()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    start=time.perf_counter()
    for step in range(600):
        x,y=batch(64,train)
        loss=nn.functional.cross_entropy(model(x)[:,-1],y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    elapsed=time.perf_counter()-start
    model.eval()
    scores={}
    with torch.no_grad():
        for delay in [0,8,16,32,64]:
            g=torch.Generator().manual_seed(20000+a.seed)
            scores[str(delay)]=sum(int((model(x)[:,-1].argmax(-1)==y).sum()) for x,y in [batch(128,g,delay=delay) for _ in range(8)])/1024
    report[name]=dict(parameters=sum(p.numel() for p in model.parameters()),training_seconds=elapsed,accuracy_by_delay=scores)
print(json.dumps(report,indent=2))
Path(f"phase10-{a.seed}.json").write_text(json.dumps(report,indent=2))
