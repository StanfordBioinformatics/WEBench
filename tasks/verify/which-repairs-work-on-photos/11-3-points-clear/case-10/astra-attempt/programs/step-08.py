# WHY: Analyze weight-sign bounds over the whole nonnegative feature cone and class-row geometry.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for j in [-1]+list(range(10)):
    a=A if j<0 else A+D1[j]
    b=B if j<0 else B+D2[j]
    ap=(a[:,:-1]>=0).all(axis=1)
    an=(a[:,:-1]<=0).all(axis=1)
    fullp=ap&(a[:,-1]>=0)
    fulln=an&(a[:,-1]<=0)
    print(j,"all nonnegative/nonpositive rows (without bias)",ap.sum(),an.sum(),
          "including bias",fullp.sum(),fulln.sum(),
          "row positive fraction quantiles",np.round(np.quantile((a[:,:-1]>0).mean(axis=1),[0,.1,.25,.5,.75,.9,1]),3))
print("\nPairwise row-contrast compression vs underlying candidates")
# Candidate 5: undo its known weaker hound-group scale in candidate 1, then compare row mixing.
base5=B+D2[1].copy()
g=[3,4,8,9]
base5[g]=B[g]+(32/15)*D2[1,g]
mix5=(B+D2[5])@np.linalg.pinv(base5)
print("Candidate5 mapping after removing group-scale difference:\n",mix5)
print("Residual",np.linalg.norm(B+D2[5]-mix5@base5))
# Candidate7: estimate its three paired row-interpolation coefficients from non-bias centered columns.
print("Candidate7 vs source row-pair contrast scales")
for a,b in [(0,7),(1,4),(3,9)]:
    x=B[a,:-1]-B[b,:-1]; y=(B+D2[7])[a,:-1]-(B+D2[7])[b,:-1]
    # Remove constant direction, isolating class-contrast structure from row-mean equalization.
    x=x-x.mean(); y=y-y.mean()
    scale=x@y/(x@x)
    print(a,b,"contrast scale",scale,"residual",np.linalg.norm(y-scale*x))
