# WHY: Independently verify every claim in the saved equality certificate using exact Fractions and sparse affine expressions.
import numpy as np, time
from fractions import Fraction as F

t=time.time()
W=np.load("/work/weights_copy.npz")
C=np.load("/work/answer.npz")
expected={"verdict","x","a_kind","a_group","a_scale","b_kind","b_group","b_scale"}
assert set(C.files)==expected
assert C["verdict"].shape==(1,) and C["verdict"][0]==1
assert C["x"].shape==(16,) and np.all(np.abs(C["x"])<=1)
for p in ("a","b"):
    for key in ("kind","group","scale"):
        a=C[f"{p}_{key}"]
        assert a.shape==(3,256) and a.dtype==np.float64 and np.isfinite(a).all()
    assert np.all(C[f"{p}_kind"]==2)
    g=C[f"{p}_group"]
    assert np.all((g>=0)&(g<=511)&(g==np.floor(g)))
    s=C[f"{p}_scale"]
    assert np.all((s>=1e-12)&(s<=1e12))

def frac(v):
    return F.from_float(float(v))
def clean(e):
    return {k:v for k,v in e.items() if v}
def add(e,k,v):
    e[k]=e.get(k,F(0))+v
def upper(e, intervals):
    result=e.get(None,F(0))
    for k,c in e.items():
        if k is not None:
            lo,hi=intervals[k]
            result+=c*(hi if c>=0 else lo)
    return result

intervals={("x",j):(F(-1),F(1)) for j in range(16)}
definitions={}
checked=0
for layer in range(1,4):
    layer_groups=set()
    for n,p in (("A","a"),("B","b")):
        w=W[f"{n}_W{layer}"]; b=W[f"{n}_b{layer}"]
        for i in range(256):
            z={None:frac(b[i])}
            for j in np.flatnonzero(w[i]):
                if layer==1:
                    add(z,("x",int(j)),frac(w[i,j]))
                else:
                    gprev=int(C[f"{p}_group"][layer-2,j])
                    sprev=frac(C[f"{p}_scale"][layer-2,j])
                    add(z,("g",layer-1,gprev),frac(w[i,j])*sprev)
            z=clean(z)
            scale=frac(C[f"{p}_scale"][layer-1,i])
            k=int(C[f"{p}_group"][layer-1,i])
            gkey=("g",layer,k)
            e={key:v/scale for key,v in z.items()}
            if gkey in definitions:
                assert e==definitions[gkey], ("proportionality failure",n,layer,i)
            else:
                definitions[gkey]=e
                intervals[gkey]=(F(0),max(F(0),upper(e,intervals)))
            layer_groups.add(k)
            checked+=1
    print("Independently verified layer",layer,"with",len(layer_groups),"groups.")

outputs={}
for n,p in (("A","a"),("B","b")):
    e={None:frac(W[f"{n}_b4"][0])}
    for j in range(256):
        k=int(C[f"{p}_group"][2,j])
        s=frac(C[f"{p}_scale"][2,j])
        add(e,("g",3,k),frac(W[f"{n}_W4"][0,j])*s)
    outputs[n]=clean(e)
assert outputs["A"]==outputs["B"], "output expressions differ"
print("PASS:",checked,"unit claims checked exactly; output affine expressions are identical.")
print("Scale range:", min(C["a_scale"].min(),C["b_scale"].min()),
      max(C["a_scale"].max(),C["b_scale"].max()))
print("Independent rational verification seconds:",time.time()-t)
