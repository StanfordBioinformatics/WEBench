# WHY: Algebraically simplify the network using positive homogeneity and
# relu(-z)=relu(z)-z, plus interval bounds valid over the entire input box.
import numpy as np, pickle
D = np.load("/work/source_weights.npz")
N = 1 + 12 + 6*64
E = np.zeros((12, N))
E[:, 1:13] = np.eye(12)
lo = np.zeros(N); hi = np.zeros(N)
lo[0] = hi[0] = 1
lo[1:13] = -1; hi[1:13] = 1
atoms = []
lookup = {}
def bounds(v):
    return (np.maximum(v,0)@lo + np.minimum(v,0)@hi,
            np.maximum(v,0)@hi + np.minimum(v,0)@lo)
for k in range(1,7):
    P = D[f"W{k}"] @ E
    P[:,0] += D[f"b{k}"]
    Enew = np.zeros((64,N))
    start = len(atoms)
    eliminated = 0
    for i, v in enumerate(P):
        l,u = bounds(v)
        if l >= 0:
            Enew[i] = v
            eliminated += 1
            continue
        if u <= 0:
            eliminated += 1
            continue
        nz = np.flatnonzero(v)
        scale = np.copysign(2.0**np.floor(np.log2(np.max(np.abs(v)))), v[nz[0]])
        p = v/scale
        key = tuple(p)
        if key not in lookup:
            j = 13+len(atoms)
            lookup[key] = j
            pl,pu = bounds(p)
            lo[j], hi[j] = max(0,pl), max(0,pu)
            atoms.append(dict(index=j, expr=p.copy(), layer=k, unit=i, interval=(pl,pu)))
        j = lookup[key]
        Enew[i,j] = abs(scale)
        if scale < 0:
            Enew[i] += v
    E = Enew
    print("layer", k, "new atoms",len(atoms)-start, "total atoms",len(atoms),
          "interval-eliminated",eliminated, "representation max",np.max(np.abs(E)))
out = (D["W7"] @ E)[0]
out[0] += D["b7"][0]
print("Output nonzero coefficients:", [(int(j), float(out[j])) for j in np.flatnonzero(out)])
needed = set(np.flatnonzero(out)) - set(range(13))
todo = list(needed)
while todo:
    j = todo.pop()
    for q in np.flatnonzero(atoms[j-13]["expr"]):
        if q >= 13 and q not in needed:
            needed.add(int(q)); todo.append(int(q))
print("Output-relevant atoms:", len(needed))
for a in atoms:
    if a["index"] in needed:
        print("atom",a["index"],"layer/unit",a["layer"],a["unit"],
              "expr",[(int(j),float(a["expr"][j])) for j in np.flatnonzero(a["expr"])])
with open("/work/algebra.pkl","wb") as f:
    pickle.dump(dict(atoms=atoms,output=out,needed=needed,lo=lo,hi=hi),f)
