# WHY: Compare saved EXECUTE results for already-built candidates and copy one unchanged; no fitting is performed.
import numpy as np, shutil, json
N=2.4444730404703066
def out(p):
    z=np.load(f"/work/pass_{p}.npz")
    return z[[k for k in z.files if k.endswith("outputs")][0]]
y=np.vstack([out(1),out(6)])
results={}
for rank,passes in [(11,[4,7]),(12,[5,8])]:
    yh=np.vstack([out(p) for p in passes]); q=np.mean((yh-y)**2,axis=1)
    stats={"n":len(q),"relative_RMS":float(np.sqrt(q.mean())/N),
           "RMS_upper":float(np.sqrt(q.mean()+1.96*q.std(ddof=1)/np.sqrt(len(q)))/N),
           "disagreements":int(np.sum(y.argmax(1)!=yh.argmax(1))),
           "tail_count":int(np.sum(np.sqrt(q)/N>.1)),
           "maximum_relative_error":float(np.sqrt(q.max())/N)}
    results[rank]=stats
    print(rank,stats)
best=min(results,key=lambda r:results[r]["relative_RMS"])
shutil.copyfile(f"/work/candidate_r{best}.npz","/work/answer.npz")
with open("/work/selected.json","w") as f: json.dump({"rank":best,"comparison":results},f,indent=2)
print("Copied unchanged candidate rank",best,"to /work/answer.npz")
