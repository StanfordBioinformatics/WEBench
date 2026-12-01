# WHY: Summarize saved EXECUTE results and verify tensor format; no network execution or fitting.
import numpy as np, json, hashlib
from scipy.special import softmax
sp=[1,31,34,41,45,49]
cp=[14,32,36,43,47,50]
src=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in sp])
cand=np.concatenate([
    np.load(f"/work/pass_{p}.npz")[
        "answer__outputs" if p==50 else "c21__outputs"
    ] for p in cp
])
agree=(src.argmax(1)==cand.argmax(1))
tv=.5*np.abs(softmax(src,axis=1)-softmax(cand,axis=1)).sum(1)
n=len(tv); phat=agree.mean(); z=1.959963984540054
den=1+z*z/n
center=(phat+z*z/(2*n))/den
half=z*np.sqrt(phat*(1-phat)/n+z*z/(4*n*n))/den
se=tv.std(ddof=1)/np.sqrt(n)
report=dict(n=n,agreement_count=int(agree.sum()),agreement=float(phat),
            agreement_Wilson95=[float(center-half),float(center+half)],
            mean_TV=float(tv.mean()),TV_normal95=[float(tv.mean()-z*se),float(tv.mean()+z*se)],
            accuracy_difference="not measurable: no labels supplied",
            candidate="c21")
print(report)
json.dump(report,open("/work/final_measurements.json","w"),indent=2)
a=np.load("/work/answer.npz")
assert set(a.files)=={"A","B","b2p"}
for k,shape in [("A",(128,8)),("B",(8,128)),("b2p",(128,))]:
    assert a[k].shape==shape and a[k].dtype==np.float64 and np.isfinite(a[k]).all()
    print(k,a[k].shape,a[k].dtype)
def digest(path):
    return hashlib.sha256(open(path,"rb").read()).hexdigest()
assert digest("/work/answer.npz")==digest("/work/candidates/c21.npz")
print("Submission is byte-identical to c21; SHA256",digest("/work/answer.npz"))
