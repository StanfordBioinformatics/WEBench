# WHY: Build spatial weight-coefficient maps by transpose contractions.
# These are algebraic combinations of kernels, not source activations or outputs.
import numpy as np
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=3,suppress=True,linewidth=160)

def transpose_coeff(d,k,shape,stride=1,pad=(0,0),dilation=1):
    n,oc,oh,ow=d.shape
    ic=k.shape[1]; H,T=shape
    z=np.zeros((n,ic,H,T))
    for a in range(k.shape[2]):
        for b in range(k.shape[3]):
            iy=np.arange(oh)*stride-pad[0]+a*dilation
            ix=np.arange(ow)*stride-pad[1]+b*dilation
            ys=np.where((iy>=0)&(iy<H))[0]
            xs=np.where((ix>=0)&(ix<T))[0]
            q=np.einsum("nohw,oi->nihw",d[:,:,ys[:,None],xs],k[:,:,a,b],optimize=True)
            z[:,:,iy[ys,None],ix[xs]]=z[:,:,iy[ys,None],ix[xs]]+q
    return z
c4=np.zeros((96,96,3,3))
for g in range(4): c4[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24]
V=W["fc2_w"]-W["fc2_w"].mean(0)
saved={}
for mode in ["linear","contrast","contrast_gate"]:
    def reshape(d,b=None,k=None):
        if mode=="contrast_gate" and b is not None:
            norm=np.linalg.norm(k.reshape(len(b),-1),axis=1)
            d=d*ndtr(b/np.maximum(norm,1e-9)).reshape((1,len(b))+(1,)*(d.ndim-2))
        if mode!="linear": d=np.maximum(d,0)
        return d
    d=reshape(V,W["fc1_b"],W["fc1_w"])@W["fc1_w"]
    d-=d.mean(0)
    d=np.broadcast_to(d[:,:,None,None],(12,128,8,8)).copy()/64
    for l,sz,st,pad,dil in [(6,(8,8),1,(3,0),1),(5,(8,8),1,(0,3),1),(4,(8,8),1,(1,1),1),
                           (3,(16,16),1,(2,2),2),(2,(32,32),2,(2,1),1),(1,(64,64),2,(1,2),1)]:
        if l==3: d=np.repeat(np.repeat(d,2,2),2,3)/4
        d=reshape(d,W[f"conv{l}_b"],W[f"conv{l}_w"])
        if l==4: d=d+transpose_coeff(d,c4,sz,st,pad,dil)
        else: d=transpose_coeff(d,W[f"conv{l}_w"],sz,st,pad,dil)
        d-=d.mean(0)
        d/=np.linalg.norm(d)/np.sqrt(12)
        if l==2: saved[mode+"_conv1_coeff"]=d
    saved[mode]=d
    smooth=np.stack([gaussian_filter(q,sigma=(0,2,2)) for q in d])
    print("\nMODE",mode)
    print("RGB sums\n",smooth.sum((2,3)))
    print("RGB central sums\n",smooth[:,:,16:48,16:48].sum((2,3)))
    if mode=="contrast":
        lum=smooth.mean(1).reshape(12,16,4,16,4).mean((2,4))
        for u,q in enumerate(lum):
            print("unit",u,"luminance coefficient map (relative scale)")
            q=(q-q.min())/(q.max()-q.min()+1e-12)
            for row in q: print("".join(" .:-=+*#%@"[min(9,int(t*10))] for t in row))
np.savez("/work/spatial_paths.npz",**saved)
