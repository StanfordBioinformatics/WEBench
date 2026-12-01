# WHY: Compare saved EXECUTE results for the two fixed candidates; no weights are
# estimated from the outputs. Copy the selected pre-existing file unchanged.
import numpy as np, shutil
from pathlib import Path
N=2.696576195974192
source=np.vstack([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(25,29)])
out1=np.vstack([np.load(f"/work/pass_{p}.npz")["answer__outputs"] for p in range(25,29)])
out2=np.vstack([np.load(f"/work/pass_{p}.npz")["rank11_keep76__outputs"] for p in (29,30)])
scores={}
for name,out in [("rank11",out1),("rank11_keep76",out2)]:
    previous=np.load("/work/comparison_"+name+".npz")
    fresh=np.mean((out-source)**2,axis=1)
    ag=out.argmax(axis=1)==source.argmax(axis=1)
    v=np.r_[previous["squared_errors"],fresh]
    agreement=np.r_[previous["agreement"],ag]
    scores[name]=(int((~agreement).sum()),float(v.mean()))
    np.savez("/work/paired_"+name+".npz",squared_errors=v,agreement=agreement)
    print(name,"n",len(v),"relative_RMS",np.sqrt(v.mean())/N,
          "fresh32_relative_RMS",np.sqrt(fresh.mean())/N,
          "disagreements",int((~agreement).sum()),
          "tail_count",int(sum(v>(.1*N)**2)),
          "RMS_95_upper_this_sample",np.sqrt(v.mean()+1.96*v.std(ddof=1)/np.sqrt(len(v)))/N)
winner=min(scores,key=scores.get)
shutil.copyfile("/work/"+winner+".npz","/work/answer.npz")
Path("/work/selected_candidate.txt").write_text(winner)
print("Selected existing candidate:",winner)
print("Further validation: validate_4.npy through validate_23.npy, 160 fresh vectors.")
