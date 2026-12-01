# WHY: Analyze only saved EXECUTE outputs and record the fixed validation plan.
import numpy as np, json
N=2.722005621256529
source=np.load("/work/pass_1.npz")["source__outputs"]
report={}
for p,name in [(2,"keep_positive"),(3,"keep_negative"),(4,"balanced")]:
    out=np.load(f"/work/pass_{p}.npz")[name+"__outputs"]
    e2=np.mean((out-source)**2,axis=1)
    r={"n":len(e2),"relative_rms":float(np.sqrt(e2.mean())/N),
       "max_relative_error":float(np.sqrt(e2.max())/N),
       "agreements":int(np.sum(out.argmax(axis=1)==source.argmax(axis=1))),
       "tail_count":int(np.sum(np.sqrt(e2)/N>.1))}
    report[name]=r
    print(name,r)
open("/work/initial_comparison.json","w").write(json.dumps(report,indent=2))
# Check the 12 affine carriers by domain bounds, without evaluating inputs.
z=np.load("/work/answer.npz")
lo=W["box_lo"]; hi=W["box_hi"]
lower=np.maximum(z["V"][-12:],0)@lo+np.minimum(z["V"][-12:],0)@hi+z["d"][-12:]
print("Affine-carrier box lower bounds:",lower)
open("/work/validation_plan.json","w").write(json.dumps({
    "candidate":"/work/answer.npz","initial_source_pass":1,"initial_candidate_pass":2,
    "additional_passes":"5 through 50, eight distinct calibration vectors per pass",
    "additional_inputs":"batch_00.npy through batch_45.npy",
    "weights_frozen":True},indent=2))
