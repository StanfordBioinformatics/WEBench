# WHY: Analyze already-returned EXECUTE outputs and validate the fixed submission, without running a network.
import numpy as np, hashlib
S=np.load("/work/all_source_measurements.npz")
L0=S["L"]
L1=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"]
                   for i in range(13,25)]).reshape(4,36,4)
p0=L0.argmax(-1); p1=L1.argmax(-1)
for v,name in enumerate(("original","flip","positive shift","negative shift")):
    eligible=p0[v,:4]==0
    print(name,
          "target",int(np.sum(p1[v,:4][eligible]==1)),"/",int(eligible.sum()),
          "close",int(np.sum(p0[v,4:12]==p1[v,4:12])),"/ 8",
          "unrelated",int(np.sum(p0[v,12:]==p1[v,12:])),"/ 24")
eligible=p0[:,:4]==0
print("All variants target:",int(np.sum((p1[:,:4]==1)&eligible)),"/",int(eligible.sum()))
print("All variants close:",int(np.sum(p0[:,4:12]==p1[:,4:12])),"/ 32")
print("All variants unrelated:",int(np.sum(p0[:,12:]==p1[:,12:])),"/ 96")
print("Non-target changed indices (variant,index):",np.argwhere((p0!=p1)&(np.arange(36)[None,:]>=4)).tolist())
F=np.load("/work/answer.npz")
for k,shape in (("U",(128,4)),("V",(4,129))):
    assert F[k].shape==shape and F[k].dtype==np.float64
    assert np.isfinite(F[k]).all() and np.max(np.abs(F[k]))<=1e6
assert set(F.files)=={"U","V"}
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
print("Rank of submitted change",np.linalg.matrix_rank(F["U"]@F["V"]))
