# WHY: Analyze affine coefficients and global box bounds to identify the structure of the discrepancy.
import numpy as np
S = np.load("/work/symbolic.npz")
C = np.load("/work/certificate.npz")
P = np.load("/work/l2_alignment.npz")
R1 = S["reps1"][:,:17]
r = np.abs(R1[:,1:]).sum(axis=1)
print("First-layer bias/radius quantiles:",
      np.quantile(R1[:,0]/r,[0,.1,.25,.5,.75,.9,1]))
print("First-layer representative upper-bound quantiles:",
      np.quantile(R1[:,0]+r,[0,.1,.25,.5,.75,.9,1]))
print("Representative first-layer expressions (constant then input coefficients):")
for k in list(range(10))+[15,46,52,96,111,139,171,179]:
    print(k,R1[k].tolist())
print("First-layer group differences used by unmatched layer-2 pairs:",
      np.flatnonzero(np.any(P["deltas"][:,17:197]!=0,axis=0)).tolist())
for a,b,d in P["pairs"][:8]:
    a=int(a); b=int(b)
    ia=np.flatnonzero((C["A_kind"][1]==2)&(C["A_group"][1]==a))[0]
    ib=np.flatnonzero((C["B_kind"][1]==2)&(C["B_group"][1]==b))[0]
    sa=C["A_scale"][1,ia]; sb=C["B_scale"][1,ib]
    print("Pair units/scales",ia,ib,sa,sb,
          "A bounds",S["A_lb2"][ia],S["A_ub2"][ia],
          "B bounds",S["B_lb2"][ib],S["B_ub2"][ib])
print("Output affine constants",S["A_Y"][0],S["B_Y"][0])
