# WHY: Final analysis of saved EXECUTE results plus weight/box checks; no network evaluations or weight changes.
import numpy as np, json, hashlib
from pathlib import Path

def load(p,k):
    return np.load(f"/work/pass_{p}.npz")[k]

ys=[load(1,"source__outputs"),load(4,"source__outputs")]
yh=[load(3,"retain_pair9__outputs"),load(6,"retain_pair9__outputs")]
affine_mins=[]
for p in range(7,51):
    r=np.load(f"/work/pass_{p}.npz")
    ys.append(r["source__outputs"])
    yh.append(r["answer__outputs"])
    affine_mins.append(float(r["answer__hidden"][:,-12:].min()))
y=np.concatenate(ys)
yhat=np.concatenate(yh)
assert y.shape==yhat.shape==(384,12)
N=2.4444730404703066

def wilson(k,n):
    z=1.96
    p=k/n
    den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return float(max(0,center-half)),float(min(1,center+half))

def summarize(a,b):
    sq=np.mean((a-b)**2,axis=1)
    rel=np.sqrt(sq)/N
    n=len(sq)
    same=int(np.sum(a.argmax(1)==b.argmax(1)))
    tail=int(np.sum(rel>0.1))
    return {
        "n":n,
        "relative_rms":float(np.sqrt(sq.mean())/N),
        "relative_rms_95_upper":float(np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(n))/N),
        "maximum_relative_error":float(rel.max()),
        "class_matches":same,
        "agreement_wilson_95":wilson(same,n),
        "tail_events":tail,
        "tail_wilson_95":wilson(tail,n),
    }

report={"all_measured":summarize(y,yhat),
        "post_selection":summarize(y[32:],yhat[32:])}
print(json.dumps(report,indent=2))
Path("/work/validation_report.json").write_text(json.dumps(report,indent=2))

P=np.load("/work/answer.npz")
S=np.load("/work/source_arrays.npz")
assert set(P.files)=={"V","d","C","e"}
shapes={"V":(96,128),"d":(96,),"C":(12,96),"e":(12,)}
for k,shape in shapes.items():
    assert P[k].shape==shape and P[k].dtype==np.float64
    assert np.isfinite(P[k]).all() and np.max(np.abs(P[k]))<=1e12
    print(k, P[k].shape, str(P[k].dtype), "max magnitude",float(np.max(np.abs(P[k]))))
B=P["V"][-12:]
lower=np.maximum(B,0)@S["box_lo"]+np.minimum(B,0)@S["box_hi"]+P["d"][-12:]
print("certified affine-unit lower bounds over the entire box:",lower)
print("minimum measured affine-unit preactivation:",min(affine_mins))
assert np.min(lower)>0
assert Path("/work/answer.npz").read_bytes()==Path("/work/retain_pair9.npz").read_bytes()
print("unchanged SHA256:",hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest())
