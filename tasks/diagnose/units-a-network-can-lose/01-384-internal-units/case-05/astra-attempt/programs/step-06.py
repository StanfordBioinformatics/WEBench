# WHY: Summarize bounds and identify near-algebraic cancellation structure in the weights.
import numpy as np
z=np.load("/work/source_weights.npz"); r=np.load("/work/reduced.npz"); q=np.load("/work/lp_bounds.npz")
C=z["W2"]; G,D=r["G"],r["D"]; v=z["W3"][0]; H=np.c_[G,D]; gi=r["gi"]
print("tightest upper bounds",[(int(j),round(q["UB"][j],4),round(q["LB"][j],4)) for j in np.argsort(q["UB"])[:35]])
print("singleton-group affine rows")
for i in range(192):
    if np.sum(gi==gi[i])==1: print(i,z["W1"][i].tolist(),float(z["b1"][i]))
candidates=[]
for i in range(192):
    for j in range(i+1,192):
        if v[i]*v[j]<0:
            d=v[i]*H[i]+v[j]*H[j]
            n=np.count_nonzero(d)
            candidates.append((n,i,j,np.max(np.abs(d))))
print("smallest weighted differences",sorted(candidates)[:30])
for j in [5,11,88,93,129,171,180,183]:
    print("row",j,"v",v[j],"G signs",int(np.sum(G[j]>0)),int(np.sum(G[j]<0)),
          "G max",G[j].max(),"D",D[j].tolist())
print("pair 80,117 exceptions")
dd=C[:,80]+.5*C[:,117]
for j in np.flatnonzero(dd): print(j,dd[j])
print("93,180 reduced weighted diff", (v[93]*H[93]+v[180]*H[180]).tolist())
