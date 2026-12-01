# WHY: Arrange existing LP witnesses using weight-only influence scores, without fitting to EXECUTE results.
import numpy as np, pickle, math, json
R=pickle.load(open("/work/perturbation_lps.pkl","rb"))
used={r["ka"] for r in sorted(R,key=lambda r:r["score"],reverse=True)[:8]}
remaining=sorted([r for r in R if r["ka"] not in used],
                 key=lambda r:abs(r["gap"]*r["influence"][1]),reverse=True)
manifest=[]
for j in range(0,len(remaining),8):
    batch=remaining[j:j+8]
    path=f"/work/remaining_candidates_{j//8:02d}.npy"
    np.save(path,np.clip(np.array([r["x"] for r in batch]),-1,1))
    manifest.append({"path":path,"groups":[r["ka"] for r in batch],
                     "signed_scores":[r["gap"]*r["influence"][1] for r in batch]})
print(json.dumps(manifest,indent=2))
json.dump(manifest,open("/work/candidate_manifest.json","w"))
