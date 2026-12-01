# WHY: Summarize completed EXECUTE tests and verify the saved edit's numerical structure; no network is run.
import numpy as np
S=np.load("/work/source_measurements.npz")
before=np.argmax(S["L"],axis=1)
after_logits=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in [16,17,18]])
after=np.argmax(after_logits,axis=1)
eligible=np.arange(4)[before[:4]==0]
print("Target success:",int((after[eligible]==2).sum()),"/",len(eligible))
print("Close retention:",int((after[4:12]==before[4:12]).sum()),"/ 8")
print("Unrelated retention:",int((after[12:]==before[12:]).sum()),"/ 24")
print("Changes (image, breed, before, after):")
for i in np.flatnonzero(after!=before):
    print(int(i),int(S["breeds"][i]),int(before[i]),int(after[i]))
D=np.load("/work/answer.npz")
print("Keys:",D.files)
for k in D.files:
    a=D[k]
    print(k,a.shape,a.dtype,"finite",np.isfinite(a).all(),"max magnitude",float(np.abs(a).max()))
print("Only changed first-layer row:",np.flatnonzero(np.any(D["U"]!=0,axis=1)))
