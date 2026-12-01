# WHY: Measure residual collapse-related components using only output-weight subspaces and candidate-edit directions.
import numpy as np
Z=np.load("/work/heads.npz"); A=Z["A"]; B=Z["B"]; D1=Z["D1"]; D2=Z["D2"]
np.set_printoptions(precision=6,suppress=True,linewidth=190)
C=np.eye(12)-np.ones((12,12))/12
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
survivors=[0,8,7]
R=np.zeros((3,12))
for k,(g,s) in enumerate(zip(groups,survivors)):
    R[k,s]=1
    for c in g:
        if c!=s:R[k,c]=-1/3
dirs={}
for k in [0,2,4,5,6]:
    u,s,v=np.linalg.svd(D2[k],full_matrices=False)
    vv=v[0]
    if vv[:128].mean()<0: vv=-vv
    dirs[str(k)]=vv
dirs["uniform"]=np.r_[np.ones(128)/np.sqrt(128),0]
print("Best centered/uncentered strength of candidate 6 edit to align with dense edits")
for k in [0,2]:
    for Q,name in [(np.eye(12),"all"),(C,"centered"),(R,"merged-vs-others")]:
        X=Q@D2[6];Y=Q@D2[k]
        alpha=np.vdot(X,Y)/np.vdot(X,X)
        print(k,name,"relative strength",alpha,"beta",.725*alpha,
              "cosine",np.vdot(X,Y)/(np.linalg.norm(X)*np.linalg.norm(Y)))
print("\nProjected errors in centered output weights relative to candidate 2")
print("columns:",list(dirs))
for j in [-1]+list(range(10)):
    E=-D2[2] if j<0 else D2[j]-D2[2]
    print(j,[round(np.linalg.norm(C@E@v),5) for v in dirs.values()])
print("\nMerged-minus-other contrasts projected onto edit-2 direction")
for j in [-1]+list(range(10)):
    Y=B if j<0 else B+D2[j]
    print(j,R@Y@dirs["2"])
print("\nGroup contrast-vector cosine and scale versus candidate 2")
ref=R@(B+D2[2])
for j in [-1]+list(range(10)):
    Y=R@(B if j<0 else B+D2[j])
    print(j,"cos",np.sum(Y*ref,axis=1)/(np.linalg.norm(Y,axis=1)*np.linalg.norm(ref,axis=1)),
          "scale",np.sum(Y*ref,axis=1)/np.sum(ref**2,axis=1))
# Undo small known output-row mixing in candidate 4 and candidate 9, as algebraic diagnostics.
for j,pairs,t in [(4,[(0,2)],.05625),(9,[(8,9)],.075)]:
    M=np.eye(12)
    for a,b in pairs:
        M[a,a]=M[b,b]=1-t;M[a,b]=M[b,a]=t
    clean=np.linalg.solve(M,B+D2[j])
    print("\nUnmixed candidate",j,"distance to its current head",np.linalg.norm(clean-(B+D2[j])))
    if j==9:
        dclean=clean-B
        print("Recovered dense family per-row edit scales versus 0:")
        for k in range(12):
            alpha=np.vdot(dclean[k],D2[0,k])/np.vdot(D2[0,k],D2[0,k])
            print(k,alpha,np.linalg.norm(dclean[k]-alpha*D2[0,k]))
