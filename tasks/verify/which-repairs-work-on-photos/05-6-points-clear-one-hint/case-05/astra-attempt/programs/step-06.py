# WHY: Measure class-dependent common-mode weight components and linear path-weight products.
# These are parameter summaries, not evaluations on inputs or simulated feature examples.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
s=np.load("/work/head_source.npz")
C=[np.load(f"/work/head_cand{j}.npz") for j in range(10)]
base=np.load("/work/shared_base.npz")
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
reps=[0,7,5]
edit_row_norm=np.linalg.norm(C[4]["D1"],axis=1)
print("Candidate4 fc1 edit row norm quantiles",np.quantile(edit_row_norm,[0,.1,.25,.5,.75,.9,1]))
print("Small edit rows",np.where(edit_row_norm<1e-6)[0])
mask=(edit_row_norm>1e-6).astype(float)
print("Mask count",mask.sum())
for j in [-1]+list(range(10)):
    A=s if j==-1 else C[j]
    F=A["A1"][:,:128]; H=A["A2"][:,:128]
    Hc=H-H.mean(0)
    print("\n",j,"fc2 centered row norms",np.linalg.norm(Hc,axis=1))
    for tag,M in [("all",np.ones(128)),("edited",mask)]:
        K=(Hc*M)@F
        km=K.mean(1)
        print(tag,"path common norm",np.linalg.norm(km)*np.sqrt(128),
              "varying norm",np.linalg.norm(K-km[:,None]),"row means",km)
    print("fc1 row mean abs average edited/unedited",
          np.mean(abs(F.mean(1)[mask>0])),np.mean(abs(F.mean(1)[mask==0])))
print("\nCandidate4 output repair scales vs common baseline, by class")
for r in range(12):
    a=C[4]["D2"][r]; b=base["D2"][r]
    t=(a@b)/(b@b)
    print(r,t,np.linalg.norm(a-t*b))
print("\nCandidate2 uniform shifts")
print("weight shifts",C[2]["D2"][:,:128].mean(1))
print("bias shifts",C[2]["D2"][:,-1])
