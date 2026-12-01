# WHY: Report final-candidate diagnostics from EXECUTE files and validate parameter invariants; no network execution or fitting occurs.
import numpy as np, json, hashlib
N=2.4444730404703066
def summarize(src,pred):
    err2=np.mean((pred-src)**2,axis=1); n=len(err2)
    good=int(np.sum(src.argmax(axis=1)==pred.argmax(axis=1)))
    tail=int(np.sum(np.sqrt(err2)/N>.1))
    def wilson(k):
        z=1.96; p=k/n; den=1+z*z/n
        mid=(p+z*z/(2*n))/den
        radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
        return [float(mid-radius),float(mid+radius)]
    return {"n":n,"relative_rms":float(np.sqrt(err2.mean())/N),
            "relative_rms_95_upper":float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N),
            "class_agreements":good,"agreement_Wilson95":wilson(good),
            "tail_count":tail,"tail_Wilson95":wilson(tail),
            "maximum_relative_error":float(np.sqrt(err2.max())/N)}
source0=np.load("/work/pass_1.npz")["source__outputs"]
pred0=np.load("/work/pass_4.npz")["tensor_opt_r10__outputs"]
new_s=[]; new_y=[]
for p in range(47,51):
    a=np.load(f"/work/pass_{p}.npz")
    new_s.append(a["source__outputs"]); new_y.append(a["answer__outputs"])
new_s=np.concatenate(new_s); new_y=np.concatenate(new_y)
idx=np.load("/work/marginal_indices.npy")
hard_s=np.load("/work/validation_272_outputs.npz")["source"][idx]
hard_y=np.concatenate([np.load(f"/work/pass_{p}.npz")["tensor_opt_r10__outputs"] for p in [43,44]])
report={"additional_32":summarize(new_s,new_y),
        "ordinary_48":summarize(np.vstack([source0,new_s]),np.vstack([pred0,new_y])),
        "targeted_32_not_random":summarize(hard_s,hard_y)}
for k,v in report.items(): print(k,v)
a=np.load("/work/answer.npz")
assert set(a.files)=={"V","d","C","e"}
shapes={"V":(84,128),"d":(84,),"C":(12,84),"e":(12,)}
for k in shapes:
    assert a[k].shape==shapes[k] and a[k].dtype==np.float64
    assert np.isfinite(a[k]).all() and np.abs(a[k]).max()<=1e12
assert open("/work/answer.npz","rb").read()==open("/work/tensor_opt_r10.npz","rb").read()
report["sha256"]=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
with open("/work/final_diagnostics.json","w") as f: json.dump(report,f,indent=2)
print("File invariants and unchanged-candidate comparison passed.")
