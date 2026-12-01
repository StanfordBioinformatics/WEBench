# WHY: Compare frozen candidates from saved EXECUTE outputs, report uncertainty,
# and copy the selected existing candidate into the submission file.
import numpy as np, json, shutil, hashlib
from scipy.special import softmax
from scipy.stats import norm

source=np.load("/work/source_all.npy")
phase=np.concatenate([np.load("/work/initial_phase.npz")["outputs"]]+[
    np.load(f"/work/pass_{k}.npz")["phase__outputs"] for k in range(30,51)])
balanced=np.concatenate([np.load("/work/initial_balanced_phase.npz")["outputs"]]+[
    np.load(f"/work/pass_{k}.npz")["balanced_phase__outputs"] for k in range(40,51)])
bi=np.r_[np.arange(32),np.arange(112,200)]
linear=np.load("/work/partial_linear_path.npz")["outputs"]

def stats(z,indices):
    t=source[indices]
    tv=np.abs(softmax(z,axis=1)-softmax(t,axis=1)).sum(axis=1)/2
    match=z.argmax(axis=1)==t.argmax(axis=1)
    n=len(z); p=match.mean(); zz=norm.ppf(.975); den=1+zz*zz/n
    center=(p+zz*zz/(2*n))/den
    rad=zz*np.sqrt(p*(1-p)/n+zz*zz/(4*n*n))/den
    se=tv.std(ddof=1)/np.sqrt(n)
    return {"n":n,"agreement":float(p),"agreement_Wilson95":[float(center-rad),float(center+rad)],
            "TV":float(tv.mean()),"TV_normal95":[float(tv.mean()-zz*se),float(tv.mean()+zz*se)]}
report={
    "phase_all200":stats(phase,np.arange(200)),
    "phase_common120":stats(phase[bi],bi),
    "balanced_common120":stats(balanced,bi),
    "phase_common112":stats(phase[:112],np.arange(112)),
    "linear_common112":stats(linear,np.arange(112))
}
for k,v in report.items(): print(k,v)
json.dump(report,open("/work/final_measurements.json","w"),indent=2)

# Select the original, unchanged phase candidate; no interpolation or correction.
shutil.copyfile("/work/phase.npz","/work/answer.npz")
a=np.load("/work/answer.npz")
assert set(a.files)=={"A","B","b2p"}
assert a["A"].shape==(128,8) and a["B"].shape==(8,128) and a["b2p"].shape==(128,)
assert all(a[k].dtype==np.float64 and np.all(np.isfinite(a[k])) for k in a.files)
print("answer SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
print("Submission is byte-identical to frozen phase candidate:",
      open("/work/answer.npz","rb").read()==open("/work/phase.npz","rb").read())
