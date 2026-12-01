# WHY: Compare first-layer weight-mean sign patterns and row-wise path tensors against the dense repair, without evaluating activations.
import numpy as np
Z=np.load("/work/heads.npz"); A=Z["A"]; B=Z["B"]; D1=Z["D1"]; D2=Z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
C=np.eye(12)-np.ones((12,12))/12
refA=A+D1[2]; refB=C@(B+D2[2])
rmean=refA[:,:128].mean(1)
smean=A[:,:128].mean(1)
importance=np.linalg.norm(refB[:,:128],axis=0)
refpaths=refB[:,:128].T[:,:,None]*refA[:,None,:]
refnorm=np.linalg.norm(refpaths)
print("Source/dense-2 mean-sign disagreements:", np.sum(np.sign(smean)!=np.sign(rmean)))
print("j: mean-sign matches to 2, importance-weighted matches, weighted mean-coordinate error, path cosine, path residual")
for j in [-1]+list(range(10)):
    X=A if j<0 else A+D1[j]
    Y=C@(B if j<0 else B+D2[j])
    m=X[:,:128].mean(1)
    match=np.sign(m)==np.sign(rmean)
    paths=Y[:,:128].T[:,:,None]*X[:,None,:]
    dot=np.vdot(paths,refpaths)
    alpha=dot/(refnorm**2)
    print(j,np.sum(match),np.sum(importance*match)/np.sum(importance),
          np.linalg.norm(importance*(m-rmean)),
          dot/(np.linalg.norm(paths)*refnorm),np.linalg.norm(paths-alpha*refpaths))
print("\nSign matches on the units whose row-mean signs changed from source to dense 2:")
changed=np.sign(smean)!=np.sign(rmean)
print("Changed units:",np.flatnonzero(changed))
for j in range(10):
    m=(A+D1[j])[:,:128].mean(1)
    print(j,np.sum((np.sign(m)==np.sign(rmean))&changed), "of",np.sum(changed))
# Additional exact comparison of candidate 6's non-bias correction subspaces.
E=D2[6,:,:128]; BW=B[:,:128]
n=np.ones(12);n[[0,7,8]]=0
G=np.zeros((12,12))
for g in [[0,1,3,11],[2,6,8,10],[4,5,7,9]]:G[np.ix_(g,g)]=.25
S=BW[[0,7,8]]
proj=S.T@np.linalg.pinv(S@S.T)@S
F=np.stack([(-n[:,None]*BW.mean(0)[None,:]).ravel(),
            (-(np.eye(12)-G)@BW@proj).ravel()],axis=1)
beta=np.linalg.lstsq(F,E.ravel(),rcond=None)[0]
print("\nCandidate 6 formula coefficients:",beta,"residual",np.linalg.norm(E.ravel()-F@beta))
