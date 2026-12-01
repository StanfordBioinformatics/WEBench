# WHY: Compare class-centered head weights and source-aligned edit components; no input or activation is evaluated.
import numpy as np
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=4,suppress=True,linewidth=190)
# Candidate 5 has a visibly isolated +0.3 output bias; remove it only in this diagnostic reference.
R1=A+D1[5]
R2=B+D2[5]
R2=R2.copy()
R2[3,-1]-=.3
center=np.eye(12)-np.ones((12,12))/12
def cos(x,y):
    return np.sum(x*y)/(np.linalg.norm(x)*np.linalg.norm(y))
def fit_scale(x,y):
    c=np.sum(x*y)/np.sum(y*y)
    return c,np.linalg.norm(x-c*y)/np.linalg.norm(x)
print("source and repaired head correlations to candidate-5 reference")
for j in [-1]+list(range(10)):
    H1=A if j<0 else A+D1[j]
    H2=B if j<0 else B+D2[j]
    # Products below are weight-matrix comparisons, not evaluations of the nonlinear head.
    P=(center@H2[:,:-1])@H1[:,:-1]
    Pr=(center@R2[:,:-1])@R1[:,:-1]
    print(j,"fc1 cosine",cos(H1,R1),"fc2 centered cosine",cos(center@H2,center@R2),
          "path-matrix cosine",cos(P,Pr),
          "norm fc2 centered",np.linalg.norm(center@H2),
          "bias centered norm",np.linalg.norm(center@H2[:,-1]))
    print(" per-group contrast norms",[
        np.linalg.norm(H2[idx]-H2[idx].mean(0))
        for idx in [[0,1,3,11],[2,4,8,10],[5,6,7,9]]])
print("\nCandidate 1 as weight-space combination of candidate 5 and source:")
for key,S,D in [("fc1",A,D1),("fc2weights",B[:,:-1],D2[:,:,:-1])]:
    X=np.column_stack([D[5].ravel(),S.ravel(),np.ones(S.size)])
    coef=np.linalg.lstsq(X,D[1].ravel(),rcond=None)[0]
    res=D[1]-(X@coef).reshape(S.shape)
    print(key,"coefficients",coef,"relative residual",np.linalg.norm(res)/np.linalg.norm(D[1]))
    print("residual singular values",np.linalg.svd(res,compute_uv=False)[:15])
    print("row mean residual norm",np.linalg.norm(res.mean(1))*np.sqrt(res.shape[1]),
          "column mean residual norm",np.linalg.norm(res.mean(0))*np.sqrt(res.shape[0]))
print("\nPairwise fc1 source-row angle change quantiles:")
for j in range(10):
    H=A+D1[j]
    c=np.sum(H*A,axis=1)/(np.linalg.norm(H,axis=1)*np.linalg.norm(A,axis=1))
    print(j,np.quantile(c,[0,.1,.5,.9,1]))
