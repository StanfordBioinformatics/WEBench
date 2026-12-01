# WHY: Analyze only saved EXECUTE outputs, verify algebraic box bounds, and copy fixed weights.
import numpy as np, shutil, json
from pathlib import Path
N=2.407997738145731
src=[]; tgt=[]
files=sorted(Path("/work").glob("pass_*.npz"),key=lambda p:int(p.stem.split("_")[1]))
for p in files:
    z=np.load(p)
    if p==files[0]:
        print("Saved result keys:",z.files)
    if "source__outputs" in z and "margin__outputs" in z:
        src.append(z["source__outputs"])
        tgt.append(z["margin__outputs"])
s=np.concatenate(src); t=np.concatenate(tgt)
err2=np.mean((t-s)**2,axis=1); n=len(err2)
rms=np.sqrt(err2.mean())/N
upper=np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N
agree=np.count_nonzero(s.argmax(axis=1)==t.argmax(axis=1))
tail=np.count_nonzero(np.sqrt(err2)/N>.1)
def wilson(k,n):
    z=1.96; p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return center-half,center+half
report={"passes":[int(p.stem.split("_")[1]) for p in files],"n":n,
        "relative_rms":float(rms),"relative_rms_95_upper":float(upper),
        "agreement_count":int(agree),"agreement_wilson":wilson(agree,n),
        "tail_count":int(tail),"tail_wilson":wilson(tail,n),
        "max_relative_error":float(np.sqrt(err2.max())/N)}
print(json.dumps(report,indent=2))
Path("/work/validation.json").write_text(json.dumps(report,indent=2))
D=np.load("/work/data.npz"); T=np.load("/work/margin.npz")
v,d=T["V"][80:],T["d"][80:]
lower=np.maximum(v,0)@D["box_lo"]+np.minimum(v,0)@D["box_hi"]+d
print("Affine-carrier box lower bounds:",lower)
shutil.copyfile("/work/margin.npz","/work/answer.npz")
print("Copied fixed margin candidate to /work/answer.npz")
