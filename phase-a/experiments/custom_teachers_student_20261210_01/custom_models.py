"""From-scratch specialist teachers and one shared multimodal Student 1."""
import torch
from torch import nn

class TemporalBlock(nn.Module):
    def __init__(self,cin,cout,dilation):
        super().__init__();self.conv1=nn.Conv1d(cin,cout,3,padding=dilation,dilation=dilation,bias=False);self.norm1=nn.GroupNorm(8,cout);self.conv2=nn.Conv1d(cout,cout,3,padding=dilation,dilation=dilation,bias=False);self.norm2=nn.GroupNorm(8,cout);self.skip=nn.Identity() if cin==cout else nn.Conv1d(cin,cout,1,bias=False);self.act=nn.ReLU()
    def forward(self,x):
        r=self.skip(x);x=self.act(self.norm1(self.conv1(x)));x=self.norm2(self.conv2(x));return self.act(x+r)

class Encoder(nn.Module):
    def __init__(self,hidden=64):
        super().__init__();self.stem=nn.Sequential(nn.Conv1d(20,32,7,stride=2,padding=3,bias=False),nn.GroupNorm(8,32),nn.ReLU());self.blocks=nn.Sequential(TemporalBlock(32,32,1),TemporalBlock(32,48,2),TemporalBlock(48,48,4));self.proj=nn.Sequential(nn.Linear(96,hidden),nn.ReLU())
    def forward(self,signal,valid):
        x=torch.cat((signal*valid.to(signal.dtype),valid.to(signal.dtype)),dim=1);x=self.blocks(self.stem(x));x=torch.cat((x.mean(-1),x.amax(-1)),dim=1);return self.proj(x)

class SpecialistTeacher(nn.Module):
    def __init__(self,kind,hr_mean=90.17094230137792,hr_std=23.38857902809899):
        super().__init__();self.kind=kind;self.encoder=Encoder(64);self.hr_mean=float(hr_mean);self.hr_std=max(float(hr_std),1e-6)
        if kind=="activity":self.uci=nn.Linear(64,6);self.pamap=nn.Linear(64,18)
        elif kind=="sleep":self.logits=nn.Linear(64,5)
        elif kind=="wesad":self.logits=nn.Linear(64,4)
        elif kind=="hr":self.regression=nn.Linear(64,1)
        else:raise ValueError(kind)
    def forward(self,signal,valid):
        feature=self.encoder(signal,valid);out={"feature":feature}
        if self.kind=="activity":out.update(uci_logits=self.uci(feature),pamap_logits=self.pamap(feature))
        elif self.kind in ("sleep","wesad"):out["logits"]=self.logits(feature)
        else:out["hr_norm"]=self.regression(feature).squeeze(-1)
        return out

class SharedStudent1(nn.Module):
    def __init__(self,hr_mean,hr_std,latent_dim=32,stats_dim=70,structural_dim=95):
        super().__init__();self.encoder=Encoder(64);self.latent=nn.Linear(64,latent_dim);self.activity_uci=nn.Linear(64,6);self.activity_pamap=nn.Linear(64,18);self.sleep=nn.Linear(64,5);self.hr=nn.Linear(64,1);self.wesad=nn.Linear(64,4);self.quality=nn.Linear(64,10);self.stats=nn.Linear(64,stats_dim);self.structural=nn.Linear(64,structural_dim);self.register_buffer("hr_mean",torch.tensor(float(hr_mean)));self.register_buffer("hr_std",torch.tensor(max(float(hr_std),1e-6)))
    def forward(self,signal,valid):
        feature=self.encoder(signal,valid)
        return {"feature":feature,"latent":self.latent(feature),"activity_uci":self.activity_uci(feature),"activity_pamap":self.activity_pamap(feature),"sleep":self.sleep(feature),"hr_norm":self.hr(feature).squeeze(-1),"hr_bpm":self.hr(feature).squeeze(-1)*self.hr_std+self.hr_mean,"wesad":self.wesad(feature),"quality":self.quality(feature),"stats":self.stats(feature),"structural":self.structural(feature)}
