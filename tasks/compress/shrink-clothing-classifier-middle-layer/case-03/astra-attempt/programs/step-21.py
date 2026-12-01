# WHY: Summarize EXECUTE outputs for the fixed final design and verify its numerical format.
import numpy as np, hashlib, json
from pathlib import Path
sources=[]; final=[]
for p in range(1,7):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1: print("EXECUTE result keys:",z.files)
    sources.append(z["source__outputs"])
for p in range(7,10):
    z=np.load(f"/work/pass_{p}.npz")
    final.append(z["answer__outputs"])
for p in [10,11]:
    z=np.load(f"/work/pass_{p}.npz")
    sources.append(z["source__outputs"])
    final.append(z["answer__outputs"])
source=np.concatenate(sources)
candidate=np.concatenate(final)
assert source.shape==candidate.shape==(64,10)
agree=np.argmax(source,axis=1)==np.argmax(candidate,axis=1)
k=int(agree.sum()); n=len(agree); rate=k/n
z=1.959963984540054
denom=1+z*z/n
center=(rate+z*z/(2*n))/denom
radius=z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/denom
print("FINAL DESIGN: agreements",k,"of",n,"rate",rate,
      "Wilson 95% interval",(center-radius,center+radius))
print("All returned logits finite:",np.isfinite(candidate).all())
a=np.load("/work/answer.npz")
print("Submission schema:",[(key,a[key].shape,str(a[key].dtype)) for key in a.files])
print("All submitted weights finite:",all(np.isfinite(a[key]).all() for key in a.files))
print("Product numerical rank:",np.linalg.matrix_rank(a["A"]@a["B"]))
digest=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
print("Submission SHA256:",digest)
report={"final_candidate_passes":[7,8,9,10,11],
        "source_passes":[1,2,3,4,5,6,10,11],
        "practice_agreement_count":k,"practice_samples":n,
        "agreement":rate,"wilson95":[center-radius,center+radius],
        "accuracy_difference":"not measured: no labels",
        "sha256":digest}
Path("/work/final_measurements.json").write_text(json.dumps(report,indent=2))
