# WHY: Compare the three previously built candidates using matching saved EXECUTE outputs.
import numpy as np, json
N=3.0045987948590565
src=[]; outputs={r:[] for r in (10,11,12)}
for p in range(1,11):
    f=np.load(f"/work/pass_{p}.npz");src.append(f["source__outputs"])
    for r in outputs:outputs[r].append(f[f"candidate_r{r}__outputs"])
for t in range(12):
    f=np.load(f"/work/pass_{11+t}.npz"); alt=np.load(f"/work/pass_{23+t}.npz")
    src.append(f["source__outputs"])
    outputs[11].append(f["candidate_r11__outputs"])
    for r in (10,12):outputs[r].append(alt[f"candidate_r{r}__outputs"])
src=np.concatenate(src)
record={}
for r in outputs:
    y=np.concatenate(outputs[r]);e2=np.mean((y-src)**2,axis=1);n=len(e2)
    rec={"n":n,"relative_RMS":float(np.sqrt(e2.mean())/N),
         "RMS_upper":float(np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(n))/N),
         "disagreements":int(np.count_nonzero(y.argmax(1)!=src.argmax(1))),
         "tail":int(np.count_nonzero(e2>(.1*N)**2)),
         "max_relative":float(np.sqrt(e2.max())/N)}
    record[str(r)]=rec
    print(r,rec)
    print("disagreement positions",np.flatnonzero(y.argmax(1)!=src.argmax(1)).tolist())
with open("/work/comparison_136.json","w") as f:json.dump(record,f,indent=2)
np.savez("/work/comparison_136.npz",source=src,
         **{f"r{r}":np.concatenate(outputs[r]) for r in outputs})
