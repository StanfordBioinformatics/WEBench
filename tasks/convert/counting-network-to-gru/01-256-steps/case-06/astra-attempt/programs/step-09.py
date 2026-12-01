# WHY: Summarize saved EXECUTE measurements and inspect the unchanged submission file; no network is run or fitted.
import numpy as np, json, hashlib
m=json.load(open("/work/design.json"))
s=np.load("/work/normalized_source.npz")["scales"]
global_max=0.0
for run in [1,2]:
    p=np.load(f"/work/pass_{run}.npz")
    e=p["answer__outputs"]-p["source__outputs"]
    global_max=max(global_max,float(np.max(np.abs(e))))
    print(f"Pass {run}:")
    print("  max absolute error",np.max(np.abs(e)))
    print("  per-output maxima",np.max(np.abs(e),axis=(0,1)))
    print("  per-sequence maxima",np.max(np.abs(e),axis=(1,2)))
    print("  RMS",np.sqrt(np.mean(e**2)))
    print("  failing steps",np.count_nonzero(np.any(np.abs(e)>1e-4,axis=2)))
    a=p["answer__state"]
    h=p["source__state"]/s
    print("  automaton discrepancy",np.max(np.abs(a[:,:,:16]-h[:,:,m["auto"]])))
    print("  carry85 discrepancy",np.max(np.abs(a[:,:,m["P"]]-h[:,:,32])))
    print("  carry109 discrepancy",np.max(np.abs(a[:,:,m["Q"]]-h[:,:,8])))
    print("  carry85 counts per sequence",np.count_nonzero(h[:,:,32],axis=1))
f="/work/answer.npz"
w=np.load(f)
expected={"W_ih":(135,3),"W_hh":(135,45),"b_ih":(135,),
          "b_hh":(135,),"V":(4,45),"c":(4,)}
assert set(w.files)==set(expected)
for k,shape in expected.items():
    assert w[k].shape==shape and w[k].dtype==np.float64
    assert np.isfinite(w[k]).all() and np.max(np.abs(w[k]))<=2**20
print("Overall measured maximum:",global_max)
print("Submission SHA256:",hashlib.sha256(open(f,"rb").read()).hexdigest())
