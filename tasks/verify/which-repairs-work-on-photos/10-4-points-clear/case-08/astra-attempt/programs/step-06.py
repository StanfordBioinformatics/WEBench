# WHY: Test float32 lattice consistency of weight-only reconstructions to identify edit scaling.
import numpy as np
from scipy.optimize import minimize_scalar
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=8,suppress=True,linewidth=180)
def quant_error(x):
    err=x-x.astype(np.float32).astype(np.float64)
    return np.sqrt(np.mean(err**2)), np.max(np.abs(err))
print("Reconstructed fc2 float32 errors:")
for j in range(10):
    print(j,quant_error(B+D2[j]))
print("\nProposed strength tests (actual update divided by strength):")
for j, strengths in [(3,[.8,1,1.55]),(4,[.705,1,1.41,2.82]),(6,[.8,.9,.95,1,1.05,1.1,1.2]),(7,[.8,.9,1,1.1,1.2]),(9,[.395,.79,.8,1])]:
    for s in strengths:
        print(j,s,quant_error(B+D2[j]/s))
# Search only finite scalar hypotheses; score is numerical precision of weights, never behavior.
grid=np.arange(0.10,3.001,.005)
for j in [3,4,6,7,9]:
    vals=[]
    for s in grid:
        e,_=quant_error(B+D2[j]/s)
        vals.append(e)
    ix=np.argsort(vals)[:8]
    print("\nCandidate",j,"best grid strengths",[(float(grid[i]),float(vals[i])) for i in ix])
print("\nLayer-one affine weight row norm and direction differences relative to candidate 7:")
ar=A+D1[7]; br=B+D2[7]; br=br-br.mean(axis=0)
for j in [3,4,5,6,7,9]:
    aj=A+D1[j]; bj=B+D2[j];bj=bj-bj.mean(axis=0)
    cos=np.sum(aj*ar,axis=1)/(np.linalg.norm(aj,axis=1)*np.linalg.norm(ar,axis=1))
    Tj=np.einsum("oi,ik->oik",bj[:,:128],aj)
    Tr=np.einsum("oi,ik->oik",br[:,:128],ar)
    print(j, "incoming-row cosine mean/min",cos.mean(),cos.min(),
          "path tensor cosine",np.vdot(Tj,Tr)/np.linalg.norm(Tj)/np.linalg.norm(Tr),
          "path relative distance",np.linalg.norm(Tj-Tr)/np.linalg.norm(Tr))
