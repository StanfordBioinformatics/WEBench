# WHY: Inspect exact affine-expression structure and sign patterns to identify suitable LP/MILP objectives.
import numpy as np,pickle,collections
C=np.load("/work/answer.npz")
with open("/work/symbolic.pkl","rb") as f:S=pickle.load(f)
l1,l2,l3=S["info"]
for l,info in enumerate(S["info"],1):
    stats=[]
    for e in info["defs"]:
        stats.append((sum(v!=0 for v in e[1:17]),
                      sum(v>0 for v in e[17:]),sum(v<0 for v in e[17:])))
    print("L",l,"support/sign patterns",collections.Counter(stats).most_common(15))
print("Layer2 A group representatives:")
seen=set()
for i in range(256):
    if C["a_kind"][1,i]!=2:continue
    g=int(C["a_group"][1,i])
    if g in seen:continue
    seen.add(g)
    row=np.array(l2["Z"]["A"][i],dtype=float)/2**l2["shift"]
    p=np.count_nonzero(row[17:]>0); m=np.count_nonzero(row[17:]<0)
    if len(seen)<=15 or p<=2 or m<=2:
        print("unit",i,"group",g,"bias",row[0],"x_nnz",np.count_nonzero(row[1:17]),
              "g+",p,"g-",m,"g range",row[17:].min(),row[17:].max(),
              "bounds_scaled",tuple(v/2**l2["shift"] for v in l2["bounds"][0][i]))
        if len(seen)<=3:
            print("full expression",[(j,float(v)) for j,v in enumerate(row) if v])
# First-layer group identities useful for LP formulation.
print("L1 representative normalized biases/radii, first20:",
      [(k,e[0],sum(abs(v) for v in e[1:])) for k,e in enumerate(l1["defs"][:20])])
