# WHY: Summarize saved EXECUTE results; this script reads outputs only and never runs or modifies a network.
from pathlib import Path
script = r'''
import numpy as np
from pathlib import Path
import hashlib
files=sorted([p for p in Path("/work").glob("pass_*.npz") if int(p.stem.split("_")[1])>=2],
             key=lambda p:int(p.stem.split("_")[1]))
ys=[]; yh=[]
for f in files:
    p=np.load(f)
    ys.append(p["source__outputs"]); yh.append(p["answer__outputs"])
ys=np.concatenate(ys); yh=np.concatenate(yh)
r=np.sqrt(np.mean((ys-yh)**2,axis=1))/2.4444730404703066
n=len(r)
def wilson(k,n):
    z=1.96; p=k/n; den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return float(mid-rad),float(mid+rad)
matches=int(np.sum(np.argmax(ys,axis=1)==np.argmax(yh,axis=1)))
tail=int(np.sum(r>.1))
print("passes",files[0].stem,"through",files[-1].stem,"n",n)
print("relative RMS",float(np.sqrt(np.mean(r*r))))
print("95% relative RMS upper",float(np.sqrt(np.mean(r*r)+1.96*np.std(r*r,ddof=1)/np.sqrt(n))))
print("relative-error quantiles",np.quantile(r,[0,.5,.9,.95,.99,1]))
print("class agreement",matches,"/",n,"Wilson",wilson(matches,n))
print("tail count",tail,"Wilson",wilson(tail,n))
print("candidate SHA256",hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest())
np.savez("/work/measurement_summary.npz",relative_errors=r,class_matches=np.argmax(ys,axis=1)==np.argmax(yh,axis=1))
'''
Path("/work/summarize_results.py").write_text(script)
exec(compile(script,"/work/summarize_results.py","exec"))
