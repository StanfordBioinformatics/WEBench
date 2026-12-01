# WHY: Write the validated counterexample and all required schema arrays; certificate fields are unused for case D.
import numpy as np

x=np.load("/work/lp_witness.npy")[0].astype(np.float64)
assert x.shape==(16,) and np.all((-1<=x)&(x<=1))
answer={
    "verdict":np.array([0.],dtype=np.float64),
    "x":x,
}
for n in ["a","b"]:
    answer[n+"_kind"]=np.zeros((3,256),dtype=np.float64)
    answer[n+"_group"]=np.zeros((3,256),dtype=np.float64)
    answer[n+"_scale"]=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",**answer)

p=np.load("/work/pass_2.npz")
print("EXECUTE result keys:",p.files)
if "net_a__outputs" in p.files and "net_b__outputs" in p.files:
    gap=float(np.abs(p["net_a__outputs"]-p["net_b__outputs"]).max())
    assert gap>1.
    print("Measured output gap:",gap)
original=np.load("/work/weights.npz")
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in original.files)
print("Saved /work/answer.npz; supplied weights unchanged.")
