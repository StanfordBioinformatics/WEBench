# WHY: Synthesize spatial filter directions by transpose-weight products; no input is evaluated by the network.
import numpy as np
from scipy.ndimage import zoom, gaussian_filter
D=np.load("/work/weights_copy.npz")
def adj(V,K,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    n,co,ho,wo=V.shape
    ci,hi,wi=shape
    out=np.zeros((n,ci,hi,wi))
    kh,kw=K.shape[-2:]
    cig=ci//groups; cog=co//groups
    for a in range(kh):
      ys=np.arange(ho)*stride-pad[0]+a*dilation
      oy=np.where((ys>=0)&(ys<hi))[0]; iy=ys[oy]
      for b in range(kw):
        xs=np.arange(wo)*stride-pad[1]+b*dilation
        ox=np.where((xs>=0)&(xs<wi))[0]; ix=xs[ox]
        for g in range(groups):
          vv=V[:,g*cog:(g+1)*cog][:,:,oy][:,:,:,ox]
          z=np.einsum("nohw,oi->nihw",vv,K[g*cog:(g+1)*cog,:,a,b],optimize=True)
          for ii,yy in enumerate(iy):
            out[:,g*cig:(g+1)*cig,yy,ix] += z[:,:,ii,:]
    return out
F=D["fc2_w"]; F=F-F.mean(0)
outputs={}
for mode in ["signed","guided"]:
    v=F.copy()
    if mode=="guided": v=np.maximum(v,0)
    v=v@D["fc1_w"]
    V=np.zeros((8,128,8,8))
    V[:,:,3:5,3:5]=v[:,:,None,None]/4
    for layer,shape,s,p,d,g in [(6,(128,8,8),1,(3,0),1,1),
                                (5,(96,8,8),1,(0,3),1,1)]:
        if mode=="guided": V=np.maximum(V,0)
        V=adj(V,D[f"conv{layer}_w"],shape,s,p,d,g)
    if mode=="guided": V=np.maximum(V,0)
    V=V+adj(V,D["conv4_w"],(96,8,8),1,(1,1),1,4)
    V=np.repeat(np.repeat(V,2,axis=2),2,axis=3)/4
    for layer,shape,s,p,d,g in [(3,(64,16,16),1,(2,2),2,1),
                                (2,(32,32,32),2,(2,1),1,1),
                                (1,(3,64,64),2,(1,2),1,1)]:
        if mode=="guided": V=np.maximum(V,0)
        V=adj(V,D[f"conv{layer}_w"],shape,s,p,d,g)
    outputs[mode]=V
np.savez("/work/spatial_filter_directions.npz",**outputs)
chars=" .:-=+*#%@"
for mode,V in outputs.items():
    print("\nMODE",mode)
    for u in range(8):
        a=gaussian_filter(V[u].mean(0),1)
        a=a.reshape(32,2,32,2).mean((1,3))
        lim=np.quantile(abs(a),.98)+1e-12
        q=np.clip(np.round((a/lim+1)*4.5),0,9).astype(int)
        print("UNIT",u,"RGB sums",V[u].sum((1,2)))
        print("\n".join("".join(chars[t] for t in row) for row in q))
