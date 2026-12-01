# WHY: Compare already-built candidates using saved EXECUTE results and copy the selected file unchanged.
import numpy as np, json
from pathlib import Path
N=2.4444730404703066
def get(p,key):
    return np.load(f"/work/pass_{p}.npz")[key]
y=np.concatenate([get(1,"source__outputs"),get(4,"source__outputs")])
results={}
for name,passes in [("base",[2,5]),("retain_pair9",[3,6])]:
    yh=np.concatenate([get(p,name+"__outputs") for p in passes])
    sq=np.mean((yh-y)**2,axis=1)
    rms=np.sqrt(sq.mean())/N
    ub=np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(len(sq)))/N
    disagree=int(np.sum(y.argmax(1)!=yh.argmax(1)))
    tail=int(np.sum(np.sqrt(sq)/N>0.1))
    results[name]={"rms":float(rms),"rms_upper":float(ub),
                   "disagreements":disagree,"tail":tail,
                   "max_relative":float(np.sqrt(sq).max()/N)}
print(json.dumps(results,indent=2))
chosen=min(results,key=lambda k:(results[k]["tail"],results[k]["disagreements"],results[k]["rms"]))
Path("/work/answer.npz").write_bytes(Path(f"/work/{chosen}.npz").read_bytes())
Path("/work/selected.json").write_text(json.dumps({"candidate":chosen,"comparison":results}))
z=np.concatenate([get(1,"source__hidden"),get(4,"source__hidden")])
for units in [[3,14,22,42,71,74,82,93,98,105,112,120],[16,38,67]]:
    print("source measured signs:",[(i,float(z[:,i].min()),float(z[:,i].max()),
                                     int(np.sum(z[:,i]<0))) for i in units])
print("Selected unchanged candidate:",chosen)
