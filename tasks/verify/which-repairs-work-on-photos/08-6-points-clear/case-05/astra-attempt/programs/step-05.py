# WHY: Measure weight-subspace relationships and composed matrix similarities, without evaluating a network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load('/work/head_analysis.npz'); A,B,D1,D2=[z[k] for k in ['A','B','D1','D2']]
# Orthogonal source-row-space and source-output-column-space projectors.
qb=np.linalg.qr(B.T)[0]
ql=np.linalg.qr(B[:,:-1].T)[0]
for j in range(10):
    r2=np.linalg.norm(D2[j]-(D2[j]@qb)@qb.T)/np.linalg.norm(D2[j])
    r1=np.linalg.norm(D1[j]-ql@(ql.T@D1[j]))/np.linalg.norm(D1[j])
    print(j,"D2 outside source rowspace",r2,"D1 outside source output-colspace",r1)
# Products of layer weights describe linear path coefficients, not network evaluations.
P=np.array([(B+D2[j])[:,:-1]@(A+D1[j]) for j in range(10)])
P-=P.mean(axis=1,keepdims=True)
X=P.reshape(10,-1); n=np.linalg.norm(X,axis=1)
print("Centered linear-path cosines:\n",(X@X.T)/np.outer(n,n))
print("Centered linear-path norms:",n)
for j in range(10):
    S=A+D1[j]; T=B+D2[j]
    print(j,"head singulars A",np.linalg.svd(S,compute_uv=False)[:6],
          "B",np.linalg.svd(T,compute_uv=False)[:6])
# Evaluate how much each edit preserves within-group class differences in weight space.
groups=[[0,1,3,4],[5,6,9,11],[7,2,8,10]]
for j in range(10):
    out=[]
    for ids in groups:
        s=B[ids]-B[ids].mean(axis=0)
        t=(B+D2[j])[ids]-(B+D2[j])[ids].mean(axis=0)
        out += [np.sum(s*t)/np.linalg.norm(s)/np.linalg.norm(t),np.linalg.norm(t)/np.linalg.norm(s)]
    print(j,"within-group cosine/norm ratios",np.round(out,4))
