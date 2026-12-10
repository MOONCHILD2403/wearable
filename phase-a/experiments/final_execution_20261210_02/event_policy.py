"""Transparent DSP-candidate routing policy; not a clinical event detector."""
from dataclasses import dataclass
from enum import Enum

class Decision(str,Enum):
    SEND="SEND"
    RETAIN="RETAIN"
    DEFER="DEFER"

@dataclass
class BufferedItem:
    sample_id:str
    timestamp:int
    latent:bytes
    attempts:int=0

class DSPEventRouter:
    def __init__(self,capacity=8,min_valid_fraction=.25,min_confidence_margin=.04,max_attempts=3):
        if capacity<1:raise ValueError("capacity must be positive")
        self.capacity=capacity;self.min_valid_fraction=min_valid_fraction;self.min_confidence_margin=min_confidence_margin
        self.max_attempts=max_attempts;self.queue=[];self.last_sent_timestamp=None;self.last_sent_sample_id=None
    def route(self,*,sample_id,timestamp,dsp_candidate,valid_fraction,confidence_margin,latent,delivery_ok=True):
        if len(latent)!=16:raise ValueError("expected the compact 16-byte INT8 latent")
        if not dsp_candidate:return Decision.RETAIN
        if not 0<=valid_fraction<=1:raise ValueError("valid_fraction must be in [0,1]")
        if valid_fraction<self.min_valid_fraction or confidence_margin<self.min_confidence_margin:return Decision.DEFER
        item=BufferedItem(sample_id,int(timestamp),bytes(latent))
        prior=next((x for x in self.queue if x.sample_id==sample_id),None)
        if prior is not None:
            prior.attempts+=1
            if not delivery_ok:
                if prior.attempts>=self.max_attempts:self.queue.remove(prior)
                return Decision.DEFER
            self.queue.remove(prior);self.last_sent_timestamp=prior.timestamp;self.last_sent_sample_id=prior.sample_id
            return Decision.SEND
        if delivery_ok:
            if self.queue:
                sent=self.queue.pop(0)
                self.last_sent_timestamp=sent.timestamp;self.last_sent_sample_id=sent.sample_id
                self.queue.append(item)
            else:
                self.last_sent_timestamp=item.timestamp;self.last_sent_sample_id=item.sample_id
            return Decision.SEND
        if len(self.queue)>=self.capacity:return Decision.DEFER
        item.attempts=1;self.queue.append(item)
        return Decision.DEFER
