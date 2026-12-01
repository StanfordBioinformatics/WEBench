# WHY: Verify the universal symbolic rewrite against exact integer arithmetic.
# This checks coefficient identities, not network activations at any input.
import numpy as np, pickle

with open("/work/symbolic.pkl","rb") as f:
    saved=pickle.load(f)

def integerize(a):
    a=np.asarray(a,dtype=np.float64)
    e=max((float(v).as_integer_ratio()[1].bit_length()-1 for v in a.flat),default=0)
    vals=np.array([int(v) for v in np.ldexp(a,e).flat],dtype=object).reshape(a.shape)
    return vals,e

def verified_affine(A,H,b):
    C=A@H
    C[:,12]+=b
    ai,ea=integerize(A)
    hi,eh=integerize(H)
    bi,eb=integerize(b)
    ci,ec=integerize(C)
    E=max(ea+eh,eb,ec)
    exact=(ai@hi)*(1<<(E-ea-eh))
    exact[:,12]+=bi*(1<<(E-eb))
    observed=ci*(1<<(E-ec))
    assert np.array_equal(exact,observed), "Floating coefficient product was not exact"
    return C

atoms=[]; lookup={}
H=np.zeros((12,13)); H[:,:12]=np.eye(12)
for k in range(1,7):
    A=verified_affine(W[f"W{k}"],H,W[f"b{k}"])
    rows=[]
    for a in A:
        nz=np.flatnonzero(a)
        if not len(nz):
            rows.append({})
            continue
        scale=np.ldexp(1.,int(np.frexp(np.max(np.abs(a)))[1])-1)
        if a[nz[0]]<0:
            scale=-scale
        r=a/scale
        key=tuple((int(j),float(r[j])) for j in np.flatnonzero(r))
        if key not in lookup:
            lookup[key]=13+len(atoms)
            atoms.append(dict(key))
        row={lookup[key]:abs(scale)}
        if scale<0:
            for j in nz:
                row[int(j)]=row.get(int(j),0.)+float(a[j])
        rows.append(row)
    H=np.zeros((64,13+len(atoms)))
    for i,row in enumerate(rows):
        for j,v in row.items():
            H[i,j]=v
    print("Layer",k,": exact coefficient identity verified")
out=verified_affine(W["W7"],H,W["b7"]).ravel()
assert atoms==saved["atoms"]
assert np.array_equal(out,saved["out"])
print("Output identity verified; all saved symbolic coefficients are exact.")
