# WHY: Decompose output-weight edits into group means and within-group contrasts.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,DA,DB=(z[k] for k in ("A","B","dA","dB"))
groups=[[0,1,3,4],[2,8,10,7],[5,6,9,11]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("source row means",B[:,:-1].mean(axis=1))
u0,s0,v0=np.linalg.svd(DA[0],full_matrices=False)
for j in [0,2,3,4,7]:
    u,s,v=np.linalg.svd(DA[j],full_matrices=False)
    if v[0,:128].sum()<0: u[:,0]*=-1; v[0]*=-1
    print("fc1",j,"right min/max/negative",v[0].min(),v[0].max(),sum(v[0]<0),
          "left/right abs cos to0",abs(u[:,0]@u0[:,0]),abs(v[0]@v0[0]))
print("Output edits: fraction of norm outside constant hidden-coordinate direction")
for j in range(10):
    R=DB[j,:,:-1]
    Q=R-R.mean(axis=1,keepdims=True)
    print(j,np.linalg.norm(Q)/np.linalg.norm(R),"bias",np.linalg.norm(DB[j,:,-1]))
print("Group statistics for repaired output weights")
for j in [-1]+list(range(10)):
    C=B if j<0 else B+DB[j]
    print("\n",j)
    for group in groups:
        lost=group[:3]; target=group[-1]
        t=C[target]-C[lost].mean(axis=0)
        contrasts=C[lost]-C[lost].mean(axis=0)
        print(group,"target-vs-lost norm",np.linalg.norm(t),
              "mean",t[:-1].mean(),"bias",t[-1],
              "lost-contrast norm",np.linalg.norm(contrasts))
print("\nDB3 fit to source per-row constant and group contrasts")
# Fits here are solely between weight matrices, not examples or model behavior.
for j in [3,9]:
    R=DB[j,:,:-1]
    residual=R-R.mean(axis=1,keepdims=True)
    print(j,"centered svals",np.linalg.svd(residual,compute_uv=False))
    for group in groups:
        print(group,"centered removed-row differences",
              [np.linalg.norm(residual[k]-residual[group[0]]) for k in group[:3]])
