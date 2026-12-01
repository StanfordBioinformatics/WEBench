# WHY: Summarize returned EXECUTE outputs only, and copy the prebuilt primary candidate unchanged.
import numpy as np, shutil, json
N=2.777888055906951
records=[np.load(f"/work/pass_{p}.npz") for p in range(2,10)]
print("saved result keys:",records[0].files)
source=np.concatenate([r["source__outputs"] for r in records])
summary={}
for name in ("candidate_A_oriented","candidate_B_oriented","candidate_C_oriented"):
    pred=np.concatenate([r[name+"__outputs"] for r in records])
    err2=np.mean((pred-source)**2,axis=1)
    n=len(err2)
    stats={
        "n":n,
        "relative_RMS":float(np.sqrt(err2.mean())/N),
        "relative_RMS_95_upper":float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N),
        "maximum_relative_vector_error":float(np.sqrt(err2.max())/N),
        "class_disagreements":int(np.sum(pred.argmax(1)!=source.argmax(1))),
        "tail_events":int(np.sum(np.sqrt(err2)/N>.1))
    }
    summary[name]=stats
    print(name,stats)
shutil.copyfile("/work/candidate_A_oriented.npz","/work/answer.npz")
open("/work/comparison_summary.json","w").write(json.dumps(summary,indent=2))
