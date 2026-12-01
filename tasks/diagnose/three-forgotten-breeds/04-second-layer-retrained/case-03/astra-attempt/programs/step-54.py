# WHY: Summarize completed EXECUTE measurements and save the selected three-class mask.
import numpy as np
from scipy.special import softmax
groups={
 "flat":[2,3,5,6,9,31,32,33,34,35,36,37,38],
 "shaded":[12,13,14,15,24,25,26,27],
 "fullbody":[17,18,19,20,21,28,29,30],
 "closeup":[16]
}
all_z=[]
for name,passes in groups.items():
 z=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in passes])
 all_z.append(z)
 p=softmax(z,axis=1)
 print(name, "samples",len(z),
       "mean probabilities for 0,2,6",np.round(p[:,[0,2,6]].mean(0),5))
z=np.concatenate(all_z);p=softmax(z,axis=1);pred=z.argmax(1)
print("STRUCTURED PROBE SUMMARY: class, total wins, mean P, own-probe wins, own mean P")
for j in range(16):
 own=np.arange(len(z))%16==j
 print(j,int(np.sum(pred==j)),round(float(p[:,j].mean()),5),
       int(np.sum(pred[own]==j)),round(float(p[own,j].mean()),5))
print("Lowest aggregate mean probabilities:",np.argsort(p.mean(0))[:6])
mask=np.zeros(16,dtype=np.float64)
mask[[0,2,6]]=1.0
np.savez("/work/answer.npz",mask=mask)
np.savez("/work/final_measurements.npz",
         mean_probability=p.mean(0),
         win_count=np.bincount(pred,minlength=16),
         structured_passes=np.array(sum(groups.values(),[]),dtype=np.int64))
print("Saved /work/answer.npz:",mask,"dtype",mask.dtype)
