# WHY: Evaluate a weight-derived, rank-six inverse-update model against unchanged trunk weight geometry.
import numpy as np
from scipy.optimize import minimize_scalar
Z=np.load('/work/source_weights.npz'); D0=np.load('/work/drift_analysis.npz')
A=Z['fc1_w']; B=D0['B0']; B=B-B.mean(0)
F=Z['conv6_w'].reshape(128,-1); F/=np.linalg.norm(F,axis=1,keepdims=True)
G=F@F.T; ix=np.triu_indices(128,1)
E=Z['mislabel_matrix'].T-np.eye(12)
L=B.T@E@B
print("L rank",np.linalg.matrix_rank(L),"norm",np.linalg.norm(L),"eigenvalues",np.linalg.eigvals(E@(B@B.T)))
np.set_printoptions(precision=5,suppress=True,linewidth=180)
def stats(Ar):
    H=Ar.T@Ar
    beta=G[ix]@H[ix]/(G[ix]@G[ix])
    return np.corrcoef(G[ix],H[ix])[0,1],np.std(H[ix]-beta*G[ix]),beta,np.linalg.norm(Ar-A)
for eta in [-.4,-.2,0.,.05,.1,.2,.3,.4,.5,.6]:
    Ar=np.linalg.solve(np.eye(128)+eta*L,A)
    print("inverse eta",eta,"stats",stats(Ar),"top s",np.linalg.svd(Ar,compute_uv=False)[:8])
for eta in [0.,.1,.2,.4,.8,1.2]:
    Ar=A-eta*L@A
    print("linear eta",eta,"stats",stats(Ar))
# Groupwise inverse-update coefficients, evaluated only using matrix relationships.
Ls=[]
for ids in ([2,8,10],[5,9,11]):
    Eg=np.zeros_like(E); Eg[:,ids]=E[:,ids]
    Ls.append(B.T@Eg@B)
for pair in [(0,0),(.2,0),(0,.2),(.2,.2),(.4,0),(0,.4),(.4,.4)]:
    Ar=np.linalg.solve(np.eye(128)+pair[0]*Ls[0]+pair[1]*Ls[1],A)
    print("group eta",pair,stats(Ar))
