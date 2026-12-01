# WHY: Form class-derived adjoint-filter templates using only weights, without a forward pass or input optimization.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=3,suppress=True,linewidth=160)
Q=[[0,3,5,6],[1,2,4,7]]
F=np.array(W["fc2_w"])
for q in Q: F[q]-=F[q].mean(axis=0)
A=F@W["fc1_w"]
def adj(D,K,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    B,O,ho,wo=D.shape
    I=K.shape[1]*groups
    X=np.zeros((B,I,*shape))
    for group in range(groups):
        os=slice(group*(O//groups),(group+1)*(O//groups))
        ins=slice(group*(I//groups),(group+1)*(I//groups))
        for y in range(K.shape[2]):
            desty=np.arange(ho)*stride+y*dilation-pad[0]
            iy=np.where((desty>=0)&(desty<shape[0]))[0]
            for x in range(K.shape[3]):
                destx=np.arange(wo)*stride+x*dilation-pad[1]
                ix=np.where((destx>=0)&(destx<shape[1]))[0]
                Z=np.einsum("bohw,oi->bihw",D[:,os][:,:,iy[:,None],ix],K[os,:,y,x],optimize=True)
                X[:,ins, desty[iy,None],destx[ix]]+=Z
    return X
templates={}
for rect in [False,True]:
  for normalized in [False,True]:
    for pool in ["center","uniform"]:
      D=np.zeros((8,128,8,8))
      if pool=="center": D[:,:,3:5,3:5]=A[:,:,None,None]/4
      else: D[:]=A[:,:,None,None]/64
      def prep(D):
          if rect: D=np.maximum(D,0)
          return D/(np.linalg.norm(D.reshape(8,-1),axis=1)[:,None,None,None]+1e-12)
      for l in [6,5,4,3,2,1]:
        D=prep(D)
        K=np.array(W[f"conv{l}_w"])
        if normalized:
            K/=np.linalg.norm(K.reshape(K.shape[0],-1),axis=1)[:,None,None,None]
        if l==6: D=adj(D,K,(8,8),pad=(3,0))
        if l==5: D=adj(D,K,(8,8),pad=(0,3))
        if l==4: D=D+adj(D,K,(8,8),pad=(1,1),groups=4)
        if l==3:
            D=np.repeat(np.repeat(D,2,axis=2),2,axis=3)/4
            D=adj(D,K,(16,16),pad=(2,2),dilation=2)
        if l==2: D=adj(D,K,(32,32),stride=2,pad=(2,1))
        if l==1: D=adj(D,K,(64,64),stride=2,pad=(1,2))
      name=f"rect{int(rect)}_norm{int(normalized)}_{pool}"
      templates[name]=D
      smooth=gaussian_filter(D,sigma=(0,0,1.5,1.5))
      ms=np.mean(smooth[:,:,12:52,12:52],axis=(2,3))
      print(name,"RGB means, normalized by template RMS")
      scale=np.sqrt(np.mean(D*D,axis=(1,2,3)))
      print(ms/scale[:,None])
      if rect and not normalized and pool=="center":
        print("Smoothed luminance templates, independently scaled:")
        for j in range(8):
          T=smooth[j].mean(axis=0).reshape(32,2,32,2).mean(axis=(1,3))
          lo,hi=np.quantile(T,[.02,.98])
          T=np.clip((T-lo)/(hi-lo+1e-12),0,1)
          chars=" .:-=+*#%@"
          print("UNIT",j)
          for row in T: print("".join(chars[int(v*9)] for v in row))
np.savez("/work/adjoint_templates.npz",**templates)
