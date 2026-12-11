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
report={}
for adaptive in [True,False]:
    m=SRN(adaptive=adaptive)
    x=torch.randn(2,24,32,requires_grad=True)
    y=m(x)
    assert y.shape==x.shape and torch.isfinite(y).all()
    err=float((y[:,:12]-m(x[:,:12])).abs().max().detach())
    assert err<1e-5
    y.square().mean().backward()
    grads=[p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    report[str(adaptive)]=dict(parameters=sum(p.numel() for p in m.parameters()),active_parameters=sum(p.numel() for p in m.parameters() if p.grad is not None),prefix_error=err,gradient_norm=float(x.grad.norm()),shape=list(y.shape))
print(json.dumps(report,indent=2))
Path("phase08.json").write_text(json.dumps(report,indent=2))
