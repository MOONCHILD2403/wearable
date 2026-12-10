"""Locality-aware batches retaining the prior run's exact sampling policy."""
from collections import defaultdict
import numpy as np
from custom_data import TaskIndex


class LocalityTaskIndex(TaskIndex):
    """Sample exactly as TaskIndex, but load each selected shard once/batch."""
    def batch(self,batch_size,rng,store):
        picks=[]
        for _ in range(batch_size):
            person=self.participants[int(rng.integers(len(self.participants)))]
            options=self.rows[person]
            path,indices,y=options[int(rng.integers(len(options)))]
            idx=int(indices[int(rng.integers(len(indices)))])
            picks.append((path,idx,float(y[idx]) if self.task=="hr" else int(y[idx])))
        grouped=defaultdict(list)
        for pos,(path,idx,y) in enumerate(picks):grouped[path].append((pos,idx,y))
        signals=[None]*batch_size;valids=[None]*batch_size;ys=np.empty(batch_size,dtype=np.float32 if self.task=="hr" else np.int64);ids=[None]*batch_size;participants=[None]*batch_size
        for path,rows in grouped.items():
            d=store.get(path)
            for pos,idx,y in rows:
                signals[pos]=d["signal"][idx];valids[pos]=d["valid"][idx];ys[pos]=y;ids[pos]=d["ids"][idx];participants[pos]=d["participant"]
        return {"signal":np.stack(signals),"valid":np.stack(valids),"y":ys,"ids":np.asarray(ids),"participants":np.asarray(participants),"paths":[x[0] for x in picks],"indices":np.asarray([x[1] for x in picks],dtype=np.int64)}
