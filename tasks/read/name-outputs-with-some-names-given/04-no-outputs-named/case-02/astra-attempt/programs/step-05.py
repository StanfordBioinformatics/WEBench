# WHY: Construct centered reverse weight motifs. All starting vectors come
# from the classifier weights; no source-network forward pass is performed.
import numpy as np
from scipy.ndimage import gaussian_filter
code = '''
import numpy as np
def adjoint(v,K,out_hw,stride=1,pad=(0,0),dilation=1,groups=1):
    n,co,h,w=v.shape; ci=K.shape[1]*groups
    z=np.zeros((n,ci,*out_hw))
    for g in range(groups):
        vo=v[:,g*co//groups:(g+1)*co//groups]
        kg=K[g*co//groups:(g+1)*co//groups]
        for ky in range(K.shape[2]):
            iy=np.arange(h)*stride-pad[0]+ky*dilation
            vy=np.flatnonzero((iy>=0)&(iy<out_hw[0]))
            for kx in range(K.shape[3]):
                ix=np.arange(w)*stride-pad[1]+kx*dilation
                vx=np.flatnonzero((ix>=0)&(ix<out_hw[1]))
                part=np.einsum("nohw,oi->nihw",vo[:,:,vy[:,None],vx],kg[:,:,ky,kx],optimize=True)
                for yy,y in enumerate(vy):
                    z[:,g*ci//groups:(g+1)*ci//groups,iy[y],ix[vx]]+=part[:,:,yy,:]
    return z
def reverse(W,H,contrast=False,normalize=False):
    v=np.zeros((len(H),128,8,8))
    v[:,:,3:5,3:5]=H[:,:,None,None]/4
    levels={}
    for i in [6,5,4,3,2,1]:
        K=W[f"conv{i}_w"].copy()
        if normalize: K/=np.sqrt(np.sum(K*K,axis=(1,2,3),keepdims=True))
        if i==6: v=adjoint(v,K,(8,8),pad=(3,0))
        if i==5: v=adjoint(v,K,(8,8),pad=(0,3))
        if i==4: v=v+adjoint(v,K,(8,8),pad=(1,1),groups=4)
        if i==3:
            v=np.repeat(np.repeat(v,2,axis=2),2,axis=3)/4
            v=adjoint(v,K,(16,16),pad=(2,2),dilation=2)
        if i==2: v=adjoint(v,K,(32,32),stride=2,pad=(2,1))
        if i==1: v=adjoint(v,K,(64,64),stride=2,pad=(1,2))
        levels[f"l{i}"]=v.copy()
        if i>1:
            if contrast: v-=v.mean(0,keepdims=True)
            v=np.maximum(v,0)
            v/=np.sqrt(np.mean(v*v,axis=(1,2,3),keepdims=True))+1e-12
    return levels
'''
open("/work/reverse_ops.py","w").write(code)
exec(code)
F=W["fc2_w"]-W["fc2_w"].mean(0)
H=np.maximum(F @ W["fc1_w"],0)
out={}
for contrast in [False,True]:
    R=reverse(W,H,contrast)
    for k,v in R.items(): out[f"{contrast}_{k}"]=v
np.savez_compressed("/work/center_motifs.npz",**out)
chars=" .:-=+*#%@"
V=out["True_l1"]
V=gaussian_filter(V,(0,0,2.5,2.5))
def render(a):
    a=a[1::2,1::2]
    lo,hi=np.quantile(a,[.03,.97])
    return ["".join(chars[int(t*9)] for t in row)
            for row in np.clip((a-lo)/(hi-lo+1e-12),0,1)]
for start in range(0,12,3):
    blocks=[render(V[u].mean(0)) for u in range(start,start+3)]
    print("UNITS",start,start+1,start+2)
    print("\n".join("  ".join(lines) for lines in zip(*blocks)))
print("Central 32x32 RGB means:", np.round(V[:,:,16:48,16:48].mean((2,3)),3))
