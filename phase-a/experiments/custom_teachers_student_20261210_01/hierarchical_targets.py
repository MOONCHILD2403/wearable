"""Train-independent statistical and structural signal targets with masks."""
import numpy as np

def compute_hierarchy(signal,valid):
    x=np.asarray(signal,dtype=np.float32);m=np.asarray(valid,dtype=bool)
    if x.ndim!=3 or m.shape!=x.shape:raise ValueError("expected signal/valid [N,C,T]")
    n,c,t=x.shape;count=m.sum(axis=-1);den=np.maximum(count,1);masked=np.where(m,x,0.)
    mean=masked.sum(-1)/den;center=np.where(m,x-mean[:,:,None],0.);var=(center*center).sum(-1)/den;std=np.sqrt(np.maximum(var,0));rms=np.sqrt((masked*masked).sum(-1)/den);energy=(masked*masked).sum(-1)
    xmax=np.max(np.where(m,x,-np.inf),axis=-1);xmin=np.min(np.where(m,x,np.inf),axis=-1);rng=xmax-xmin
    frac=m.mean(-1);stats=np.stack((mean,std,var,rms,rng,energy,frac),axis=-1).reshape(n,c*7)
    stat_mask=np.repeat((count>0)[:,:,None],7,axis=-1);stat_mask[:,:,-1]=True;stat_mask=stat_mask.reshape(n,c*7)
    # Five per-channel descriptors: normalized trend slope, adjacent variation,
    # centered sign transition rate, lag-1 autocorrelation, short-lag periodicity.
    struct=np.zeros((n,c,5),np.float32);smask=np.zeros((n,c,5),bool)
    pair_m=m[:,:,:-1]&m[:,:,1:];pair_n=pair_m.sum(-1)
    time=np.linspace(-.5,.5,t,dtype=np.float32)[None,None,:]
    for j in range(c):
        ok=m[:,j];ct=count[:,j];valid_ct=ct>1;smask[:,j,0]=valid_ct
        tt=np.where(ok,time[:,0,:],0.);tx=np.where(ok,x[:,j],0.);tmean=tt.sum(-1)/np.maximum(ct,1);xmean=tx.sum(-1)/np.maximum(ct,1);cov=((tt-tmean[:,None])*(x[:,j]-xmean[:,None])*ok).sum(-1);tv=(((tt-tmean[:,None])**2)*ok).sum(-1);struct[:,j,0]=np.divide(cov,tv,out=np.zeros_like(cov),where=tv>1e-8)
        smask[:,j,1]=pair_n[:,j]>0;diff=np.abs(x[:,j,1:]-x[:,j,:-1]);struct[:,j,1]=(diff*pair_m[:,j]).sum(-1)/np.maximum(pair_n[:,j],1)
        smask[:,j,2]=pair_n[:,j]>0;a=x[:,j,:-1]-mean[:,j,None];b=x[:,j,1:]-mean[:,j,None];struct[:,j,2]=(((a*b)<0)&pair_m[:,j]).sum(-1)/np.maximum(pair_n[:,j],1)
        for lag in range(1,t):
            if lag not in (1,2,4,8,16):continue
            lm=m[:,j,:-lag]&m[:,j,lag:];ln=lm.sum(-1);aa=x[:,j,:-lag]-mean[:,j,None];bb=x[:,j,lag:]-mean[:,j,None];num=(aa*bb*lm).sum(-1);va=(aa*aa*lm).sum(-1);vb=(bb*bb*lm).sum(-1);corr=np.divide(num,np.sqrt(np.maximum(va*vb,1e-12)),out=np.zeros_like(num),where=ln>=3)
            if lag==1:struct[:,j,3]=corr;smask[:,j,3]=ln>=3
            elif lag==2:period=np.abs(corr);pmask=ln>=3
            else:
                use=ln>=3;period=np.where(use,np.maximum(period,np.abs(corr)),period);pmask|=use
        struct[:,j,4]=period;smask[:,j,4]=pmask
    # Pairwise channel correlations are valid only where both channel masks overlap.
    cross=[];crossmask=[]
    for i in range(c):
      for j in range(i+1,c):
        cm=m[:,i]&m[:,j];cn=cm.sum(-1);mi=(x[:,i]*cm).sum(-1)/np.maximum(cn,1);mj=(x[:,j]*cm).sum(-1)/np.maximum(cn,1);di=(x[:,i]-mi[:,None])*cm;dj=(x[:,j]-mj[:,None])*cm;num=(di*dj).sum(-1);denom=np.sqrt((di*di).sum(-1)*(dj*dj).sum(-1));ok=(cn>=3)&(denom>1e-8);cross.append(np.divide(num,denom,out=np.zeros_like(num),where=ok));crossmask.append(ok)
    struct=np.concatenate((struct.reshape(n,c*5),np.stack(cross,axis=-1)),axis=-1).astype(np.float32);struct_mask=np.concatenate((smask.reshape(n,c*5),np.stack(crossmask,axis=-1)),axis=-1)
    stats=np.where(stat_mask,stats,0.).astype(np.float32);struct=np.where(struct_mask,struct,0.).astype(np.float32)
    if not np.isfinite(stats).all() or not np.isfinite(struct).all():raise RuntimeError("nonfinite hierarchy target")
    return {"stats":stats,"stats_mask":stat_mask,"structural":struct,"structural_mask":struct_mask,"quality":frac.astype(np.float32)}

def fit_masked_scaler(paths,field,mask_field):
    """Fit feature standardization from train target shards only, streaming."""
    total=None;sums=None;squares=None
    for path in paths:
        with np.load(path,allow_pickle=False) as z:
            x=z[field].astype(np.float64);m=z[mask_field].astype(bool)
            if total is None:total=np.zeros(x.shape[1],np.int64);sums=np.zeros(x.shape[1]);squares=np.zeros(x.shape[1])
            total+=m.sum(0);sums+=(x*m).sum(0);squares+=(x*x*m).sum(0)
    mean=np.divide(sums,np.maximum(total,1));var=np.maximum(0.,np.divide(squares,np.maximum(total,1))-mean*mean);scale=np.sqrt(var);scale=np.where((scale>1e-6)&(total>1),scale,1.)
    return {"mean":mean.astype(np.float32),"scale":scale.astype(np.float32),"count":total.astype(np.int64)}
