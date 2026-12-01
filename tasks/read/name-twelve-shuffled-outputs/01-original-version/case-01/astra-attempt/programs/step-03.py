# WHY: Form spatial composite weight kernels by transpose contractions and positive-coefficient selection, without a forward evaluation.
import numpy as np
from pathlib import Path
code=r'''
import numpy as np
def contract(t,w,shape,stride=1,pad=(0,0),dil=1,groups=1):
    n,co,h,wid=t.shape
    ci=shape[0]; hh,ww=shape[1:]
    r=np.zeros((n,ci,hh,ww))
    kg=w.shape[0]//groups; ig=w.shape[1]
    for g in range(groups):
        for y in range(w.shape[2]):
            oy=np.arange(h)*stride-pad[0]+y*dil
            ys=np.flatnonzero((oy>=0)&(oy<hh))
            for x in range(w.shape[3]):
                ox=np.arange(wid)*stride-pad[1]+x*dil
                xs=np.flatnonzero((ox>=0)&(ox<ww))
                v=np.einsum('noyx,oi->niyx',t[:,g*kg:(g+1)*kg][:,:,ys][:,:,:,xs],
                            w[g*kg:(g+1)*kg,:,y,x],optimize=True)
                r[:,g*ig:(g+1)*ig,oy[ys,None],ox[xs][None,:]]+=v
    return r
def composites(W,variant="positive",normpower=0.0,seed="center"):
    f=W["fc2_w"]-W["fc2_w"].mean(axis=0)
    def select(t):
        if variant=="positive": t=np.maximum(t,0)
        return t
    def convw(l):
        w=W[f"conv{l}_w"].copy()
        if normpower:
            w/=np.linalg.norm(w.reshape(len(w),-1),axis=1)[:,None,None,None]**normpower
        return w
    t=select(f)@W["fc1_w"]
    t=select(t)
    spatial=np.zeros((8,8))
    if seed=="center": spatial[3:5,3:5]=0.25
    elif seed=="uniform": spatial[:]=1/64
    t=t[:,:,None,None]*spatial
    t=select(contract(t,convw(6),(128,8,8),pad=(3,0)))
    t=select(contract(t,convw(5),(96,8,8),pad=(0,3)))
    t=select(t+contract(t,convw(4),(96,8,8),pad=(1,1),groups=4))
    t=np.repeat(np.repeat(t,2,axis=2),2,axis=3)/4
    t=select(contract(t,convw(3),(64,16,16),pad=(2,2),dil=2))
    t=select(contract(t,convw(2),(32,32,32),stride=2,pad=(2,1)))
    t=contract(t,convw(1),(3,64,64),stride=2,pad=(1,2))
    return t
'''
Path("/work/kernel_tools.py").write_text(code)
exec(code)
out={}
for p in [0.,0.5,1.]:
    out[f"p{p}"]=composites(W,normpower=p)
np.savez("/work/composite_kernels.npz",**out)
z=out["p0.5"]
chars=" .:-=+*#%@"
for i in range(12):
    a=z[i].mean(axis=0).reshape(32,2,32,2).mean(axis=(1,3))
    a=(a-np.quantile(a,.02))/(np.quantile(a,.98)-np.quantile(a,.02))
    print("\nUNIT",i)
    for row in np.clip(a,0,1):
        print("".join(chars[min(9,int(v*10))] for v in row))
    print("RGB total",np.round(z[i].sum(axis=(1,2)),3))
