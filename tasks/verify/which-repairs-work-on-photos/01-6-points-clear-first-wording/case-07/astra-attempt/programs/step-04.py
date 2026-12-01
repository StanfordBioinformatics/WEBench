# WHY: Identify algebraic relationships between the edits and source weights, including shared repair trajectories.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
def fit(X,Y):
    c=np.vdot(X,Y)/np.vdot(X,X)
    return c,np.linalg.norm(Y-c*X),np.linalg.norm(Y)
R=np.column_stack([np.repeat(A1[:,:128].mean(axis=1)[:,None],128,axis=1),np.zeros(128)])
print("fc1 row-centering edit fit")
for j in [0,1,3,4,5,8,9]:
    print(j,fit(R,D1[j]))
print("pairwise scaled fits fc1/fc2")
for i,j in [(1,7),(3,6),(0,8),(2,4),(5,9),(1,6),(1,3)]:
    print(i,j,"fc1:",fit(D1[i],D1[j]),"fc2 weights:",fit(D2[i,:,:128],D2[j,:,:128]),"fc2 full:",fit(D2[i],D2[j]))
print("\nfc1 source sv",np.linalg.svd(A1,compute_uv=False)[:16])
print("fc1 repaired svs")
for j in range(10):
    print(j,np.linalg.svd(A1+D1[j],compute_uv=False)[:6],
          "rowsum norm",np.linalg.norm((A1+D1[j])[:,:128].sum(axis=1)))
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
P=np.zeros((12,12))
for group in groups: P[np.ix_(group,group)]=.25
C=np.eye(12)-P
print("\nclass contrast norms: source",np.linalg.norm(C@A2),"group means",np.linalg.norm(P@A2))
for j in range(10):
    B=A2+D2[j]
    print(j,"within-group",np.linalg.norm(C@B),"groupmeans",np.linalg.norm(P@B),
          "contrast delta",np.linalg.norm(C@D2[j]),
          "group delta",np.linalg.norm(P@D2[j]))
print("\nTop fc1 edit right vectors vs row span A2 / source A1")
for j in [0,1,2,3,4,5,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print(j,"s",s[:4],"left source-fc2 fit",np.linalg.norm(u[:,0]-A2[:,:128].T@np.linalg.lstsq(A2[:,:128].T,u[:,0],rcond=None)[0]))
    for k in [0]:
        print(" right min/mean/max/std",np.min(v[k,:128]),np.mean(v[k,:128]),np.max(v[k,:128]),np.std(v[k,:128]))
print("source col-average norm:",np.linalg.norm(A1[:,:128].mean(axis=0)))
