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

class SRNFast(SRN):
    def forward(self,x):
        h=self.slots.unsqueeze(0).expand(x.shape[0],-1,-1)
        q=self.q(x)
        wx=self.wx(x)
        states=[]
        for t in range(x.shape[1]):
            g=torch.sigmoid((q[:,t,None,:]*self.key(h)).sum(-1,keepdim=True)/math.sqrt(x.shape[-1]))
            u=torch.tanh(wx[:,t,None,:]+self.wh(h)+self.slots)
            h=(1-g)*h+g*u
            states.append(h.mean(1))
        y=x+self.wo(torch.stack(states,1))
        return y+self.ff(y)
class SRNMulti(SRNFast):
    def __init__(self,d=48,k=4,mode="both"):
        super().__init__(d,k)
        self.mode=mode
        self.register_buffer("rates",torch.tensor([1.,.5,.25,.125]).view(1,k,1))
    def forward(self,x):
        h=self.slots.unsqueeze(0).expand(x.shape[0],-1,-1)
        q=self.q(x)
        wx=self.wx(x)
        states=[]
        for t in range(x.shape[1]):
            g=torch.sigmoid((q[:,t,None,:]*self.key(h)).sum(-1,keepdim=True)/math.sqrt(x.shape[-1]))
            if self.mode in ("rates","both"):g=g*self.rates
            context=h
            if self.mode in ("coupling","both"):
                context=.75*h+.25*h.mean(1,keepdim=True)
            u=torch.tanh(wx[:,t,None,:]+self.wh(context)+self.slots)
            h=(1-g)*h+g*u
            states.append(h.mean(1))
        y=x+self.wo(torch.stack(states,1))
        return y+self.ff(y)
class SRNAdaptiveRead(SRNFast):
    def __init__(self,d=48,k=4,mode="read"):
        super().__init__(d,k)
        self.mode=mode
        if mode in ("learnrate","both"):
            self.rate_logits=nn.Parameter(torch.full((k,),3.0))
    def forward(self,x):
        h=self.slots.unsqueeze(0).expand(x.shape[0],-1,-1)
        q=self.q(x)
        wx=self.wx(x)
        states=[]
        for t in range(x.shape[1]):
            g=torch.sigmoid((q[:,t,None,:]*self.key(h)).sum(-1,keepdim=True)/math.sqrt(x.shape[-1]))
            if self.mode in ("learnrate","both"):
                g=g*self.rate_logits.sigmoid().view(1,-1,1)
            u=torch.tanh(wx[:,t,None,:]+self.wh(h)+self.slots)
            h=(1-g)*h+g*u
            if self.mode in ("read","both"):
                w=((q[:,t,None,:]*self.key(h)).sum(-1)/math.sqrt(x.shape[-1])).softmax(1)
                states.append((w.unsqueeze(-1)*h).sum(1))
            else:
                states.append(h.mean(1))
        y=x+self.wo(torch.stack(states,1))
        return y+self.ff(y)
class SRNSpecial(SRNFast):
    def __init__(self,d=48,k=4,mode="probe"):
        super().__init__(d,k)
        self.mode=mode
        self.register_buffer("mask",~torch.eye(k,dtype=torch.bool))
    def forward(self,x):
        h=self.slots.unsqueeze(0).expand(x.shape[0],-1,-1)
        q=self.q(x)
        wx=self.wx(x)
        states=[]
        similarities=[]
        for t in range(x.shape[1]):
            g=torch.sigmoid((q[:,t,None,:]*self.key(h)).sum(-1,keepdim=True)/math.sqrt(x.shape[-1]))
            u=torch.tanh(wx[:,t,None,:]+self.wh(h)+self.slots)
            h=(1-g)*h+g*u
            z=nn.functional.normalize(h,dim=-1)
            similarities.append((z@z.transpose(-1,-2))[:,self.mask])
            states.append(h.mean(1))
        sim=torch.stack(similarities,1)
        self.slot_cosine=sim.mean().detach()
        self.diversity=sim.square().mean()
        y=x+self.wo(torch.stack(states,1))
        return y+self.ff(y)
import argparse
p=argparse.ArgumentParser()
p.add_argument("--seed",type=int,default=42)
a=p.parse_args()
torch.manual_seed(a.seed)
old=SRN(d=48)
fast=SRNFast(d=48)
fast.load_state_dict(old.state_dict())
x=torch.randn(2,48,48)
err=float((old(x)-fast(x)).abs().max().detach())
assert err<1e-5
import urllib.request,time
url="https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
data=urllib.request.urlopen(url,timeout=60).read().decode()
cut=int(len(data)*.9)
chars=sorted(set(data[:cut]))
vocab={c:i for i,c in enumerate(chars)}
unk=len(chars)
v=unk+1
def encode(s):return torch.tensor([vocab.get(c,unk) for c in s])
train=encode(data[:cut])
valid=encode(data[cut:])
d=48
class LM(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.emb=nn.Embedding(v,d)
        self.core=SRNSpecial(d=d,k=4,mode=kind) if kind!="transformer" else nn.TransformerEncoderLayer(d,4,121,dropout=0,batch_first=True,norm_first=True)
        self.head=nn.Linear(d,v)
    def forward(self,x):
        z=self.emb(x)
        if self.kind!="transformer":z=self.core(z)
        else:
            n=x.shape[1]
            p=torch.arange(n,device=x.device)[:,None]
            w=torch.exp(torch.arange(0,d,2,device=x.device)*(-math.log(10000)/d))
            pe=torch.stack([(p*w).sin(),(p*w).cos()],-1).flatten(1)
            z=self.core(z+pe,src_mask=torch.ones(n,n,dtype=torch.bool,device=x.device).triu(1))
        return self.head(z)
def batch(source,g,n=16,length=48):
    i=torch.randint(len(source)-length,(n,),generator=g)
    z=source[i[:,None]+torch.arange(length+1)]
    return z[:,:-1],z[:,1:]
held=[batch(valid,torch.Generator().manual_seed(900+i)) for i in range(32)]
report={}
for kind in ["probe","diverse01","diverse10","transformer"]:
    torch.manual_seed(a.seed)
    g=torch.Generator().manual_seed(a.seed)
    m=LM(kind)
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    curve=[]
    start=time.perf_counter()
    for step in range(1000):
        x,y=batch(train,g)
        loss=nn.functional.cross_entropy(m(x).flatten(0,1),y.flatten())
        if kind.startswith("diverse"):
            loss=loss+({"diverse01":.01,"diverse10":.1}[kind])*m.core.diversity
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        if (step+1)%200==0:
            m.eval()
            with torch.no_grad():
                ce=sum(float(nn.functional.cross_entropy(m(x).flatten(0,1),y.flatten())) for x,y in held)/len(held)
            m.train()
            curve.append(dict(step=step+1,validation_loss=ce,perplexity=math.exp(ce),bits_per_character=ce/math.log(2),slot_cosine=float(m.core.slot_cosine) if kind!="transformer" else None,slot_squared_cosine=float(m.core.diversity) if kind!="transformer" else None))
    elapsed=time.perf_counter()-start
    m.eval()
    x=encode("ROMEO:")[None,:]
    g=torch.Generator().manual_seed(123)
    with torch.no_grad():
        for _ in range(160):
            probs=m(x[:,-48:])[:,-1].softmax(-1)
            x=torch.cat([x,torch.multinomial(probs,1,generator=g)],1)
    sample="".join(chars[i] if i<unk else "?" for i in x[0].tolist())
    report[kind]=dict(parameters=sum(p.numel() for p in m.parameters()),seconds=elapsed,curve=curve,sample=sample)
    torch.save(m.state_dict(),f"phase15-{a.seed}-{kind}.pt")
print(json.dumps(report,indent=2))
Path(f"phase15-{a.seed}.json").write_text(json.dumps(dict(equivalence_error=err,models=report),indent=2))
