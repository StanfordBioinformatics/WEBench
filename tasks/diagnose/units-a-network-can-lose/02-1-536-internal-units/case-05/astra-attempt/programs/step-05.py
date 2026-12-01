# WHY: Bound simplified second-layer affine/ReLU expressions over the full box and look for sign-definite units.
import numpy as np
from collections import Counter
D=np.load("/work/weights.npz"); Q=np.load("/work/canonical.npz")
T,F,E=[Q[k] for k in ["T","F","E"]]; lo,hi=D["lo"],D["hi"]
L=T[:,-1]+np.maximum(T[:,:12],0)@lo+np.minimum(T[:,:12],0)@hi
U=T[:,-1]+np.maximum(T[:,:12],0)@hi+np.minimum(T[:,:12],0)@lo
alpha=U/(U-L); beta=-L*alpha
a_lower=(U>=-L).astype(float)
Up=E.copy(); Down=E.copy()
Up+= (np.maximum(F,0)*alpha+np.minimum(F,0)*a_lower)@T
Up[:,-1]+=np.maximum(F,0)@beta
Down+=(np.minimum(F,0)*alpha+np.maximum(F,0)*a_lower)@T
Down[:,-1]+=np.minimum(F,0)@beta
ub=Up[:,-1]+np.maximum(Up[:,:12],0)@hi+np.minimum(Up[:,:12],0)@lo
lb=Down[:,-1]+np.maximum(Down[:,:12],0)@lo+np.minimum(Down[:,:12],0)@hi
print("CROWN dead",np.flatnonzero(ub<=0).tolist(),"on",np.flatnonzero(lb>=0).tolist())
print("smallest upper bounds",sorted(enumerate(ub),key=lambda t:t[1])[:30])
print("largest lower bounds",sorted(enumerate(lb),key=lambda t:-t[1])[:30])
nneg=np.count_nonzero(F<0,axis=1); npos=np.count_nonzero(F>0,axis=1)
print("unbalanced rows")
for j in np.argsort(np.minimum(nneg,npos))[:35]:
    print(int(j),"neg",nneg[j],"pos",npos[j],"norm",np.linalg.norm(F[j]),"bias",E[j,-1],"bounds",lb[j],ub[j])
print("singular values W2 endpoints",np.linalg.svd(D["W2"],compute_uv=False)[[0,1,2,-3,-2,-1]])
np.savez("/work/crown.npz",lb=lb,ub=ub,L=L,U=U)
