# WHY: Compare constant-row corrections, rank-one directions, and classwise differences using weights only.
import numpy as np
Z=np.load("/work/heads.npz")
A1,A2=Z["A1"],Z["A2"]
D1=[Z[f"D1_{j}"] for j in range(10)]
D2=[Z[f"D2_{j}"] for j in range(10)]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
M1=np.array([d[:,:128].mean(1) for d in D1])
M2=np.array([d[:,:128].mean(1) for d in D2])
print("fc1 edit mean cosine")
print(M1@M1.T/np.linalg.norm(M1,axis=1)[:,None]/np.linalg.norm(M1,axis=1)[None,:])
print("fc2 edit mean cosine")
print(M2@M2.T/np.linalg.norm(M2,axis=1)[:,None]/np.linalg.norm(M2,axis=1)[None,:])
svds={}
for j in [0,2,3,4]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    if v[0,:128].sum()<0:
        u[:,0]*=-1
        v[0]*=-1
    svds[j]=(u,s,v)
    vec=v[0]
    source_along=A1@vec
    edit_along=D1[j]@vec
    coef=np.dot(source_along,edit_along)/np.dot(source_along,source_along)
    print("cand",j,"fc1 principal right vector summary",vec[:128].min(),vec[:128].max(),vec[:128].mean(),vec[:128].std(),"bias coord",vec[-1])
    print(" edit vs source along v: coef, cosine",coef,np.dot(source_along,edit_along)/np.linalg.norm(source_along)/np.linalg.norm(edit_along))
    print(" first right vector",vec)
print("rank1 directions 3 vs4",np.dot(svds[3][0][:,0],svds[4][0][:,0]),np.dot(svds[3][2][0],svds[4][2][0]))
print("2 vs8 differences")
B2=A2+D2[2]; B8=A2+D2[8]
print("rowdiff norms",np.linalg.norm(B2-B8,axis=1))
print("B2 row Gram normalized with B8")
print(B2@B8.T/np.linalg.norm(B2,axis=1)[:,None]/np.linalg.norm(B8,axis=1)[None,:])
for pair in [(0,10),(4,9)]:
    inds=list(pair)
    a=B2[inds,:128]
    b=B8[inds,:128]
    coef=np.linalg.lstsq(a.T,b.T,rcond=None)[0].T
    print(pair,"mix coeff",coef,"residual",np.linalg.norm(b-coef@a))
print("fc1 source & candidate rowmean summaries")
for j in [-1]+list(range(10)):
    b=A1 if j<0 else A1+D1[j]
    m=b[:,:128].mean(1)
    print(j,"quantiles",np.quantile(m,[0,.1,.25,.5,.75,.9,1]),"positive count",np.sum(m>0),
          "bias norm",np.linalg.norm(b[:,-1]))
print("fc2 source & candidate centered-output rowmeans")
for j in [-1]+list(range(10)):
    b=A2 if j<0 else A2+D2[j]
    m=b[:,:128].mean(1)
    print(j,m-m.mean(), "std",m.std())
