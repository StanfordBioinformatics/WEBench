# WHY: Analyze already-returned EXECUTE outputs and activations; this does not run a network or change weights.
import numpy as np, json
P=np.load("/work/pass_1.npz")
print("keys",P.files)
S=np.load("/work/normalized.npz")
D=json.load(open("/work/design.json"))
ys=P["source__outputs"]; yg=P["answer__outputs"]
err=np.abs(yg-ys)
print("max error",err.max())
print("per output",err.max(axis=(0,1)))
print("per sequence",err.max(axis=(1,2)))
print("RMS",np.sqrt(np.mean(err**2)), "steps over tolerance",np.count_nonzero(np.any(err>1e-4,axis=2)))
hs=P["source__state"]/S["scale"]
hg=P["answer__state"]
for src,i in D["dfa"].items():
    assert np.array_equal(hs[:,:,int(src)],hg[:,:,i]), (src,i)
print("All 16 automaton coordinates agree exactly.")
for name,src_count,src_pulse in [("c1",33,12),("c2",27,21)]:
    a,b,p=D[name]; s=D["counter_scale"]
    decoded=4*hg[:,:,a]/(3*s)-hg[:,:,b]/(6*s)
    diff=decoded-hs[:,:,src_count]
    print(name,"count error range",diff.min(),diff.max(),
          "pulse max error",np.max(np.abs(hg[:,:,p]-hs[:,:,src_pulse])),
          "source pulse counts",hs[:,:,src_pulse].sum(axis=1))
