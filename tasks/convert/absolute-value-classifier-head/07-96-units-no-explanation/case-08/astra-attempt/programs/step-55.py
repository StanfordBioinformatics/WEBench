# WHY: Final verification summary from EXECUTE results only, plus weight-file integrity checks.
import numpy as np
import hashlib
from pathlib import Path
fs=[]; gs=[]
for i in range(1,51):
    r=np.load(f"/work/pass_{i}.npz")
    fs.append(r["source__outputs"])
    gs.append(r["answer__outputs"])
f=np.concatenate(fs); g=np.concatenate(gs)
N=3.0045987948590565
err2=np.mean((g-f)**2,axis=1)
err=np.sqrt(err2)
n=len(err)
z=1.96
def wilson(k,n):
    p=k/n; den=1+z*z/n
    middle=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return (middle-half,middle+half)
agreement=int(np.sum(np.argmax(f,axis=1)==np.argmax(g,axis=1)))
tail=int(np.sum(err/N>.1))
rms=float(np.sqrt(err2.mean())/N)
rms_upper=float(np.sqrt(err2.mean()+z*err2.std(ddof=1)/np.sqrt(n))/N)
print("EXECUTE passes 1-50; calibration vectors:",n)
print("relative RMS:",rms)
print("relative RMS 95% upper expression:",rms_upper)
print("class agreement:",agreement,"/",n,"Wilson interval:",wilson(agreement,n))
print("tail events:",tail,"/",n,"Wilson interval:",wilson(tail,n))
print("maximum per-vector relative RMS error:",float(np.max(err/N)))
print("maximum absolute logit error:",float(np.max(np.abs(g-f))))
P=np.load("/work/answer.npz")
assert set(P.files)=={"V","d","C","e"}
for name,shape in [("V",(96,128)),("d",(96,)),("C",(12,96)),("e",(12,))]:
    a=P[name]
    assert a.shape==shape and a.dtype==np.float64
    assert np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e12
print("submission SHA256:",hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest())
np.savez("/work/final_verification_summary.npz",
         n=n,relative_rms=rms,relative_rms_upper=rms_upper,
         agreements=agreement,tail_events=tail,max_relative_error=np.max(err/N))
