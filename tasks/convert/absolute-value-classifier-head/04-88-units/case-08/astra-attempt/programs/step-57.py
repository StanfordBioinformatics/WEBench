# WHY: Compare saved EXECUTE outputs for the fixed candidates, without evaluating or fitting any network.
import numpy as np
N=3.0045987948590565
base=np.load("/work/comparison_136.npz")
src=[base["source"]];old=[base["r11"]]
for p in (35,36):
    f=np.load(f"/work/pass_{p}.npz")
    src.append(f["source__outputs"]);old.append(f["candidate_r11__outputs"])
src=np.concatenate(src);old=np.concatenate(old)
new=np.concatenate([np.load(f"/work/pass_{p}.npz")["candidate_contrast__outputs"] for p in range(37,47)])
for name,y in [("rank11",old),("contrast",new)]:
    e2=np.mean((y-src)**2,axis=1);n=len(e2)
    print(name,"n",n,"relative RMS",np.sqrt(e2.mean())/N,
          "RMS upper",np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(n))/N,
          "disagreements",np.count_nonzero(y.argmax(1)!=src.argmax(1)),
          "positions",np.flatnonzero(y.argmax(1)!=src.argmax(1)).tolist(),
          "tail",np.count_nonzero(e2>(.1*N)**2),"max relative",np.sqrt(e2.max())/N)
np.savez("/work/contrast_validation_152.npz",source=src,candidate=new)
