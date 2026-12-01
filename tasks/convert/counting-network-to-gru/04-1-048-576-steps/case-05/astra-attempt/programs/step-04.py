# WHY: Undo the power-of-two rescalings algebraically and inspect canonical equations.
import numpy as np
s=np.load("/work/source_weights.npz")
A,U,b,V,c=[s[k] for k in ("W","U","b","V","c")]
fsm=np.flatnonzero(U[:,0])
scale=np.ones(52)
scale[fsm]=2*np.abs(U[fsm,0])
known={4:8,51:1,25:1/8,6:1/4,43:8,47:8,
       44:1/16,37:4,18:16,36:2,24:1,34:1/8,35:1/8,30:1/8,
       48:1/8,14:1/8,45:2,26:8,13:2,16:1,5:1/4,23:1/8,
       2:1,20:1,7:4,39:16,42:1/2,46:1,
       22:1,40:8,10:1,27:4,32:8,33:2,17:1/16,38:1/2}
for i,v in known.items(): scale[i]=v
An=A*scale[None,:]/scale[:,None]
Un=U/scale[:,None]
bn=b/scale
Vn=V*scale[None,:]
np.savez("/work/canonical.npz",W=An,U=Un,b=bn,V=Vn,c=c,scale=scale,fsm=fsm)
for i in range(52):
    print(i, "b",bn[i],"U",Un[i].tolist(),
          "W",[(int(j),float(An[i,j])) for j in np.flatnonzero(An[i])],
          "V",Vn[:,i].tolist())
