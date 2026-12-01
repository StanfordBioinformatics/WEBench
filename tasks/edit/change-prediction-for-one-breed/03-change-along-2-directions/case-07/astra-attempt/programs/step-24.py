# WHY: Analyze measured outputs and prepare robustness checks without modifying the candidate.
import hashlib
import numpy as np
M=np.load("/work/measured.npz")
L1=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in [16,17,18]])
p0=M["L"].argmax(1); p1=L1.argmax(1); B=M["B"]
eligible=(B==8)&(p0==2)
close=np.isin(B,[9,10,11]); unrelated=~np.isin(B,[8,9,10,11])
for name,mask,success in [
    ("eligible target",eligible,p1==3),
    ("close retention",close,p1==p0),
    ("unrelated retention",unrelated,p1==p0)]:
    print(name,int((success&mask).sum()),"/",int(mask.sum()))
print("Changed original indices:",np.flatnonzero(p0!=p1).tolist())
ALL=np.load("/work/all_measured.npz")
for j in [32,76]:
    print("Source hidden unit",j,"mean",ALL["H"][:,j].mean(),
          "maximum",ALL["H"][:,j].max())
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/frozen_answer.sha256","w").write(digest)
print("Frozen answer SHA256:",digest)

X=np.load("/work/aug_images.npy")
ids=np.load("/work/aug_ids.npy")
chosen=np.flatnonzero(ids<12)
for k,a in enumerate(range(0,len(chosen),15)):
    np.save(f"/work/robust{k}.npy",X[chosen[a:a+15]])
np.save("/work/robust_indices.npy",chosen)
print("Prepared",len(chosen),"target/close augmented inputs in four batches.")
