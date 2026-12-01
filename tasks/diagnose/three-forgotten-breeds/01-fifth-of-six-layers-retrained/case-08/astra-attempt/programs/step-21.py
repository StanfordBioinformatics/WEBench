# WHY: Compare spatial energies of decorrelated class weight paths, independently of the folding-residual projection.
import numpy as np
from scipy.fft import dct
z=np.load("/work/weights.npz"); p=np.load("/work/padding_analysis.npz")
C=z["fc2_w"]-z["fc2_w"].mean(0); F=z["fc1_w"]; B=p["B"]
A=dct(z["conv5_w"][:,:,0,:],axis=2,norm="ortho")
variants={"signed":C@F@B,
          "positivehead":np.maximum(np.maximum(C,0)@F,0)@B}
for name,D in variants.items():
    D-=D.mean(0)
    D/=np.linalg.norm(D,axis=1)[:,None]
    for ridge in [.1,1.]:
        dual=np.linalg.solve(D@D.T+ridge*np.eye(16),D)
        dual/=np.linalg.norm(dual,axis=1)[:,None]
        Q=np.einsum("jo,oik->jik",dual,A)
        energy=(Q*Q).sum(1)
        dc=Q[:,:,0]
        vals=np.stack([energy[:,0],energy[:,1:].sum(1),
                       energy[:,0]/energy[:,1:].sum(1),
                       (np.maximum(dc,0)**2).sum(1)/(np.minimum(dc,0)**2).sum(1)],1)
        print("\n",name,"ridge",ridge,"DC energy; other energy; ratio; positive/negative DC energy")
        print(np.round(vals,3))
