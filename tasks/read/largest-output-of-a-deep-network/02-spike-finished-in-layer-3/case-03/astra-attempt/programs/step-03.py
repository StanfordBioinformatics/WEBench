# WHY: Algebraically rewrite the network using exact dyadic row scaling and ReLU identities.
# No input point or activation is evaluated.
import numpy as np, pickle, os

atoms = []
origins = []
lookup = {}
H = np.zeros((12,13), dtype=np.float64)
H[:,:12] = np.eye(12)

for k in range(1,7):
    A = W[f"W{k}"] @ H
    A[:,12] += W[f"b{k}"]
    rows = []
    newcount = 0
    for i,a in enumerate(A):
        nz = np.flatnonzero(a)
        if not len(nz):
            rows.append({})
            continue
        scale = np.ldexp(1., int(np.frexp(np.max(np.abs(a)))[1])-1)
        if a[nz[0]] < 0:
            scale = -scale
        r = a/scale
        key = tuple((int(j),float(r[j])) for j in np.flatnonzero(r))
        if key not in lookup:
            lookup[key] = 13+len(atoms)
            atoms.append(dict(key))
            origins.append((k,i))
            newcount += 1
        q = lookup[key]
        row = {q: abs(scale)}
        if scale < 0:
            for j in nz:
                row[int(j)] = row.get(int(j),0.) + float(a[j])
        rows.append(row)
    H = np.zeros((64,13+len(atoms)), dtype=np.float64)
    for i,row in enumerate(rows):
        for j,v in row.items():
            H[i,j] = v
    print("layer", k, "new atoms",newcount, "total",len(atoms))
out = (W["W7"] @ H).ravel()
out[12] += W["b7"][0]

needed = set()
def visit(j):
    if j < 13 or j in needed:
        return
    needed.add(j)
    for t in atoms[j-13]:
        visit(t)
for j in np.flatnonzero(out):
    visit(int(j))
def fmt(row):
    return " ".join(f"{v:+g}*{('x'+str(j)) if j<12 else ('1' if j==12 else 'q'+str(j))}"
                    for j,v in sorted(row.items()) if v)
print("\nOUTPUT:",fmt(dict(enumerate(out))))
print("RELEVANT ATOMS:",len(needed))
for j in sorted(needed):
    print("q"+str(j), "origin", origins[j-13], "= relu(", fmt(atoms[j-13]), ")")

os.makedirs("/work",exist_ok=True)
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump(dict(atoms=atoms, origins=origins, out=out, needed=needed),f)
