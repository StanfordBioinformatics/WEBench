# WHY: Analyze measured candidate outputs and validate the saved tensors; no forward computation.
import numpy as np
source=np.load("/work/measured.npz")["L"]
edited=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"]
                       for i in (25,26,27)])
p0=source.argmax(axis=1); p1=edited.argmax(axis=1)
breeds=np.load("/work/example_metadata.npz")["breeds"].astype(int)
for i in range(36):
    print(i,"breed",int(breeds[i]),"source",int(p0[i]),"edited",int(p1[i]),
          "logit change",round(float(np.max(np.abs(edited[i]-source[i]))),6))
eligible=np.flatnonzero((breeds==15)&(p0==3))
print("Supplied eligible target successes",int(np.sum(p1[eligible]==1)),"/",len(eligible))
print("Supplied close retained",int(np.sum(p1[4:12]==p0[4:12])),"/ 8")
print("Supplied unrelated retained",int(np.sum(p1[12:]==p0[12:])),"/ 24")
F=np.load("/work/answer.npz")
U=F["U"]; V=F["V"]
print("schema",F.files,U.shape,V.shape,U.dtype,V.dtype)
print("rank",np.linalg.matrix_rank(U@V),"max magnitude",
      max(np.abs(U).max(),np.abs(V).max()))
np.savez("/work/validation_results.npz",source=source,edited=edited,p0=p0,p1=p1)
