# WHY: Compare saved source/candidate outputs and audit the frozen submission; no network evaluation.
import numpy as np, hashlib
src=np.load("/work/all_source_measurements.npz")
Y0=src["Y"]
Y1=np.empty_like(Y0)
Y1[:,0]=np.concatenate([np.load(f"/work/pass_{p}.npz")["answer__outputs"] for p in (25,26,27)])
ay=np.concatenate([np.load(f"/work/pass_{p}.npz")["answer__outputs"] for p in range(28,49)])
meta=np.load("/work/augmentation_meta.npy")
Y1[meta[:,0],meta[:,1]]=ay
p0=Y0.argmax(axis=-1)
p1=Y1.argmax(axis=-1)
breeds=src["breeds"]
for name,tidx in [("originals",[0]),("originals plus fixed augmentations",list(range(10)))]:
    a=p0[:,tidx]; b=p1[:,tidx]
    eligible=a[:4]==0
    print(name)
    print("  all target -> 3:",np.sum(b[:4]==3),"/",b[:4].size)
    print("  source-0 target -> 3:",np.sum((b[:4]==3)&eligible),"/",eligible.sum())
    print("  close retained:",np.sum(a[4:12]==b[4:12]),"/",a[4:12].size)
    print("  unrelated retained:",np.sum(a[12:]==b[12:]),"/",a[12:].size)
print("Changes by breed, over the 10 fixed views per photograph:")
for b in range(16):
    ix=breeds==b
    print(b, int(np.sum(p0[ix]!=p1[ix])), "/", int(p0[ix].size))
print("Non-target exactly unchanged logits:",np.sum(np.all(Y0[4:]==Y1[4:],axis=-1)),"/",320)
z=np.load("/work/answer.npz")
assert set(z.files)=={"U","V"}
assert z["U"].shape==(128,8) and z["V"].shape==(8,129)
assert z["U"].dtype==np.float64 and z["V"].dtype==np.float64
assert all(np.isfinite(z[k]).all() and np.abs(z[k]).max()<=1e6 for k in z.files)
D=z["U"] @ z["V"]
assert np.count_nonzero(np.any(D!=0,axis=1))==1
assert np.any(D[55]!=0)
print("Submission SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
np.savez("/work/validation_summary.npz",source_predictions=p0,edited_predictions=p1,
         original_outputs=Y0,edited_outputs=Y1,breeds=breeds)
