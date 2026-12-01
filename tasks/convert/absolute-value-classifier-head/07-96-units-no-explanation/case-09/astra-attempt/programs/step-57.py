# WHY: Summarize all saved EXECUTE comparisons and inspect the submission format without evaluating a network.
import numpy as np
import json
from pathlib import Path
N=2.407997738145731
err2=[]; agrees=[]
for i in range(1,51):
    z=np.load(f"/work/pass_{i}.npz")
    source=z["source__outputs"]
    target=z["answer__outputs"]
    err2.extend(np.mean((target-source)**2,axis=1))
    agrees.extend(np.argmax(source,axis=1)==np.argmax(target,axis=1))
err2=np.asarray(err2); agrees=np.asarray(agrees)
n=len(err2); z=1.96
def wilson(k,n):
    p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [float(center-half),float(center+half)]
tail=int(np.sum(np.sqrt(err2)/N>.1))
report={
    "EXECUTE_passes":"1-50",
    "calibration_rows":n,
    "relative_RMS":float(np.sqrt(err2.mean())/N),
    "relative_RMS_95_upper":float(np.sqrt(err2.mean()+z*err2.std(ddof=1)/np.sqrt(n))/N),
    "class_agreements":int(agrees.sum()),
    "class_agreement_Wilson_95":wilson(int(agrees.sum()),n),
    "tail_count":tail,
    "tail_Wilson_95":wilson(tail,n),
    "maximum_relative_vector_error":float(np.max(np.sqrt(err2)/N)),
    "hidden_grading_set_tested":False
}
print(json.dumps(report,indent=2))
Path("/work/validation_report.json").write_text(json.dumps(report,indent=2))
a=np.load("/work/answer.npz")
print("Submission arrays:",[(k,a[k].shape,str(a[k].dtype)) for k in a.files])
assert set(a.files)=={"V","d","C","e"}
assert all(a[k].dtype==np.float64 and np.isfinite(a[k]).all() for k in a.files)
print("Maximum weight magnitude:",max(float(np.max(np.abs(a[k]))) for k in a.files))
