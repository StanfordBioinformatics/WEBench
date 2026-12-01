# WHY: Analyze saved diagnostic EXECUTE results only, and verify that no
# diagnostic results have changed the submitted weights.
import numpy as np, hashlib, json
Z=np.load("/work/source_arrays.npz"); X=Z["X_cal"]
R=np.load("/work/calibration_measurements.npz")
source=R["source_outputs"]; source_dec=R["source_decoded"]
out=np.concatenate([np.load(f"/work/pass_{25+j}.npz")[f"stability{j}__outputs"]
                    for j in range(4)])
dec=np.concatenate([np.load(f"/work/pass_{25+j}.npz")[f"stability{j}__decoded"]
                    for j in range(4)])
mu,lv=source[:,:8],source[:,8:]
sm,sl=out[:,:8],out[:,8:]
kl=np.sum(np.expm1(lv-sl)+(sm-mu)**2*np.exp(-sl)+sl-lv,axis=1)/16
base=np.sum((source_dec-X)**2,axis=1)
delta=np.sum((dec-X)**2,axis=1)-base
report={
    "diagnostic_mean_K":float(kl.mean()),
    "diagnostic_mean_K_upper_64":float(kl.mean()+1.96*kl.std(ddof=1)/8),
    "diagnostic_K_p95":float(np.quantile(kl,.95)),
    "diagnostic_K_p97":float(np.quantile(kl,.97)),
    "diagnostic_K_max":float(np.max(kl)),
    "diagnostic_decoded_mean_loss_relative_change":float(delta.mean()/base.mean()),
    "diagnostic_decoded_mean_loss_upper_64":float((delta.mean()+1.96*delta.std(ddof=1)/8)/base.mean())
}
print(json.dumps(report,indent=2))
for j in range(4):
    print("Fold",j,"K mean",kl[j*16:j*16+16].mean())
expected=json.load(open("/work/frozen_answer.json"))["answer_sha256"]
actual=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert actual==expected
print("Submission unchanged; SHA256:",actual)
json.dump(report,open("/work/stability_metrics.json","w"),indent=2)
