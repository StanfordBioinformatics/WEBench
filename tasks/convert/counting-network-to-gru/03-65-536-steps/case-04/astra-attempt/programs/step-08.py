# WHY: Analyze EXECUTE results against the fixed analytical construction; do not fit or change weights.
import numpy as np, json
p=np.load("/work/pass_1.npz")
a=np.load("/work/normalized.npz")
m=json.load(open("/work/design.json"))
print("Saved keys:",p.files)
err=p["answer__outputs"]-p["source__outputs"]
print("Maximum absolute error:",np.max(np.abs(err)))
print("Per-output maxima:",np.max(np.abs(err),axis=(0,1)))
print("Per-sequence maxima:",np.max(np.abs(err),axis=(1,2)))
print("RMS error:",np.sqrt(np.mean(err*err)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.max(np.abs(err),axis=2)>1e-4))
src=p["source__state"]/a["scales"][None,None,:]
dst=p["answer__state"]
auto=[int(i) for i in a["auto"]]
print("Automaton-state maximum discrepancy:",
      np.max(np.abs(dst[:,:,:20]-src[:,:,auto])))
for orig_c,orig_p,key_c,key_p,info in [
    (12,6,"count1","pulse1",m["counters"][0]),
    (7,33,"count2","pulse2",m["counters"][1])]:
    expected_encoding=1.-info["alpha"]**src[:,:,orig_c]
    print("Modulus",info["modulus"],
          "encoding max discrepancy",np.max(np.abs(dst[:,:,m[key_c]]-expected_encoding)),
          "pulse max discrepancy",np.max(np.abs(dst[:,:,m[key_p]]-src[:,:,orig_p])),
          "pulse counts",np.sum(src[:,:,orig_p],axis=1).tolist(),
          "max source count",np.max(src[:,:,orig_c]))
