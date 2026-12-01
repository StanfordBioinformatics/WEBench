# WHY: Select among fixed, already-built candidates using saved EXECUTE comparisons;
# copy the selected file unchanged and prepare disjoint validation inputs.
import numpy as np, shutil
from pathlib import Path
N=2.696576195974192
names=["rank11","rank12","rank11_keep76"]
summary={}
for name in names:
    err=[]; agree=[]
    for p in range(1,25):
        f=np.load(f"/work/pass_{p}.npz")
        src=f["source__outputs"]; out=f[name+"__outputs"]
        err.extend(np.mean((out-src)**2,axis=1))
        agree.extend(src.argmax(axis=1)==out.argmax(axis=1))
    v=np.array(err); ag=np.array(agree)
    summary[name]=(v.mean(),int((~ag).sum()))
    print(name,"n",len(v),"relative_RMS",np.sqrt(v.mean())/N,
          "RMS_95_upper_this_sample",np.sqrt(v.mean()+1.96*v.std(ddof=1)/np.sqrt(len(v)))/N,
          "projected_RMS_bound_at_n3000",np.sqrt(v.mean()+1.96*v.std(ddof=1)/np.sqrt(3000))/N,
          "max_relative_error",np.sqrt(v.max())/N,
          "disagreements",int((~ag).sum()),"tail_count",int(sum(v>(.1*N)**2)),
          "fresh_64_RMS",np.sqrt(v[16:].mean())/N)
    np.savez("/work/comparison_"+name+".npz",squared_errors=v,agreement=ag)
winner=min(names,key=lambda k:(summary[k][1],summary[k][0]))
shutil.copyfile("/work/"+winner+".npz","/work/answer.npz")
Path("/work/selected_candidate.txt").write_text(winner)
print("Selected unchanged candidate:",winner)
F=np.load("/work/source_arrays.npz"); order=np.load("/work/evaluation_order.npy")
for t in range(26):
    np.save(f"/work/validate_{t}.npy",F["calibration"][order[80+8*t:88+8*t]])
