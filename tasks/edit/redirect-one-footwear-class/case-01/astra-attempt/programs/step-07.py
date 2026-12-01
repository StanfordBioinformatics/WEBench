# WHY: Design a rank-four gated edit using weight-only output-cone optimization.
import numpy as np
from scipy.optimize import nnls
from itertools import combinations
d=np.load("/work/source_weights.npz")
A,B,C=d["W1"],d["W2"],d["W3"]
M=np.column_stack([B,d["b2"]])
boot=[1,21,116,124]
p=M[boot].mean(axis=0)+0.25*M[32]
# Near-initialization recipients selected solely by their incoming weight magnitudes.
pool=np.where(np.max(np.abs(B),axis=1)<0.15)[0]
active_outputs=np.array([0,1,2,3,4,5,6,8,9])
H=np.eye(9)-np.ones((9,9))/9
t=np.zeros(10); t[9]=1; t[5]=-1
target=H@t[active_outputs]
best=None
for ids in combinations(pool,4):
    cols=C[np.ix_(active_outputs,ids)]
    # Small coefficient penalty avoids ill-conditioned, very large routing coefficients.
    mat=np.vstack([H@cols,0.003*np.eye(4)])
    rhs=np.r_[target,np.zeros(4)]
    coeff,resid=nnls(mat,rhs)
    if best is None or resid<best[0]:
        best=(resid,np.array(ids),coeff)
resid,ids,a=best
route=C[:,ids]@a
# Fix routing normalization: two units of target-minus-merged logit per gate unit.
a*=2/(route[9]-route[5])
route=C[:,ids]@a
qdiff=(C[9]-C[5])@B
# Weight-geometric gain: added discriminant norm is twice the original linear contrast norm.
gain=np.linalg.norm(qdiff)/np.linalg.norm(p[:-1])
print("pool",pool)
print("recipient rows",ids,"routing coefficients",a,"residual",resid)
print("routing output vector",np.round(route,4))
print("gate norm",np.linalg.norm(p[:-1]),"bias",p[-1],"gain",gain)
print("original contrast norm",np.linalg.norm(qdiff))
print("removed row norms",np.linalg.norm(B[ids],axis=1))
print("gate strongest positive coefficients",[(int(i),round(p[i],3)) for i in np.argsort(p[:-1])[-12:][::-1]])
print("gate strongest negative coefficients",[(int(i),round(p[i],3)) for i in np.argsort(p[:-1])[:12]])
z=(p[:-1]@A).reshape(28,28).reshape(14,2,14,2).mean((1,3))
z/=np.max(np.abs(z))
print("gate effective receptive field:")
for row in z:
    print("".join(" .:-=+*#%@"[int(np.clip((v+1)*4.5,0,9))] for v in row))
np.savez("/work/design.npz",recipients=ids,coeff=a,gate=p,gain=np.array(gain),
         boot=np.array(boot))
