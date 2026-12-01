# WHY: Decompose anomalous conv5 weight/bias alignment into directions derived solely from downstream weights.
import numpy as np
z=np.load('/work/weights.npz')
A=z['fc2_w']-z['fc2_w'].mean(0)
B=z['fc1_w']
def avgkernel(w, size):
    kh,kw=w.shape[-2:]
    ph=(1-np.abs(np.arange(kh)-kh//2)/size)
    pw=(1-np.abs(np.arange(kw)-kw//2)/size)
    return np.einsum('oihw,h,w->oi',w,ph,pw)
for k,size in [(2,16),(3,16),(4,8),(5,8),(6,8)]:
    C=avgkernel(z[f'conv{k}_w'],size)
    s=C.sum(1); b=z[f'conv{k}_b']
    X=np.stack([np.ones(len(b)),s],1)
    beta=np.linalg.lstsq(X,b,rcond=None)[0]
    print(k,'intercept/slope',np.round(beta,4),'resid',round(np.std(b-X@beta),4))
V=avgkernel(z['conv5_w'],8)
C=avgkernel(z['conv6_w'],8)
b=z['conv5_b']; s=V.sum(1)
Ds={}
for mode,bb in [('raw',B),('pos',np.maximum(B,0))]:
    d=A@bb@C
    Ds[mode]=d
    for scale in ['none','rms','sqrt_rms']:
        rowrms=np.sqrt(np.sum(z['conv6_w']**2,axis=(0,2,3)))
        sc={'none':np.ones(128),'rms':rowrms,'sqrt_rms':np.sqrt(rowrms)}[scale]
        dd=d/sc
        # s = offset - alpha*b + class coefficients along weight-derived directions.
        X=np.column_stack([np.ones(128),-b,dd.T])
        coef=np.linalg.lstsq(X,s,rcond=None)[0]
        print(mode,scale,'offset alpha',np.round(coef[:2],3),'fit rms',round(np.std(s-X@coef),3))
        print('class coefficients',np.round(coef[2:],3),'order',np.argsort(coef[2:]).tolist())
    dn=d/np.linalg.norm(d,axis=1,keepdims=True)
    for m in [0.45,.5,.55,.6,.65,.7,.75]:
        r=b+m*s
        print(mode,'m',m,'projection',np.round(dn@r,3),'order',np.argsort(dn@r)[:6].tolist())
np.savez('/work/bias_analysis.npz',V=V,C=C,s=s,b=b,raw=Ds['raw'],pos=Ds['pos'])
