"""Compact mask-aware shared temporal encoder for the final experiment."""
import torch
from torch import nn

class TemporalBlock(nn.Module):
    def __init__(self, cin, cout, dilation):
        super().__init__()
        self.conv1=nn.Conv1d(cin,cout,3,padding=dilation,dilation=dilation,bias=False)
        self.norm1=nn.GroupNorm(8,cout)
        self.conv2=nn.Conv1d(cout,cout,3,padding=dilation,dilation=dilation,bias=False)
        self.norm2=nn.GroupNorm(8,cout)
        self.skip=nn.Identity() if cin==cout else nn.Conv1d(cin,cout,1,bias=False)
        self.act=nn.ReLU()
    def forward(self,x):
        residual=self.skip(x)
        x=self.act(self.norm1(self.conv1(x)))
        x=self.norm2(self.conv2(x))
        return self.act(x+residual)

class WearableTCN(nn.Module):
    def __init__(self, channels=10, latent_dim=16, hr_mean=90.17094230137792,
                 hr_std=23.38857902809899):
        super().__init__();self.channels=channels;self.latent_dim=latent_dim
        self.register_buffer("hr_mean",torch.tensor(float(hr_mean)))
        self.register_buffer("hr_std",torch.tensor(float(hr_std)))
        self.stem=nn.Sequential(nn.Conv1d(channels*2,32,7,stride=2,padding=3,bias=False),
                                nn.GroupNorm(8,32),nn.ReLU())
        self.blocks=nn.Sequential(TemporalBlock(32,48,1),TemporalBlock(48,48,2),TemporalBlock(48,64,4))
        self.hidden=nn.Sequential(nn.Linear(64,64),nn.ReLU())
        self.activity_uci=nn.Linear(64,6)
        self.activity_pamap=nn.Linear(64,18)
        self.sleep=nn.Linear(64,5)
        self.heart_rate=nn.Linear(64,1)
        self.latent=nn.Linear(64,latent_dim)
        self.quality=nn.Linear(64,channels)
        self.stats=nn.Linear(64,channels*2)
        self.projection=nn.Linear(64,640)
    def encode(self,signal,valid):
        if signal.ndim!=3 or signal.shape[1]!=self.channels or valid.shape!=signal.shape:
            raise ValueError("signal and mask must both be [B,10,T]")
        x=torch.cat((signal*valid,valid.to(signal.dtype)),dim=1)
        x=self.blocks(self.stem(x)).mean(dim=-1)
        return self.hidden(x)
    def forward(self,signal,valid):
        z=self.encode(signal,valid)
        return {"activity_uci_har":self.activity_uci(z),"activity_pamap2":self.activity_pamap(z),
                "sleep":self.sleep(z),"heart_rate":self.heart_rate(z).squeeze(-1),
                "latent":self.latent(z),"quality":self.quality(z),"stats":self.stats(z),
                "projection":self.projection(z)}

def parameter_count(model):
    return sum(p.numel() for p in model.parameters())
