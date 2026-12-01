# WHY: Analyze EXECUTE pass 1 as validation only; do not evaluate networks or modify the frozen candidate.
import numpy as np, hashlib, json
P=np.load("/work/pass_1.npz")
print("Saved keys:",P.files)
for j,p in enumerate(["A","B"]):
    y=P[p+"__outputs"]; yh=P["answer__outputs"][:,:,4*j:4*j+4]
    for name,sl in [("E",slice(None)),("F",slice(192,256))]:
        a=y[:,sl]; ah=yh[:,sl]
        den=np.sum((a-a.mean(axis=(0,1)))**2)
        print(p,name,"NRMSE",np.sqrt(np.sum((ah-a)**2)/den),
              "max absolute error",np.max(abs(ah-a)))
    part=np.load("/work/"+p+"_partition.npz")
    state=P[p+"__state"][:,:,part["lin"]]
    print(p,"constant-gate bank |state| max",np.max(abs(state)),
          "RMS",np.sqrt(np.mean(state**2)))
print("Candidate small-state max",np.max(abs(P["answer__state"][:,:,:13])))
record=json.load(open("/work/design_record.json"))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==record["sha256"]
print("Frozen candidate unchanged:",digest)
