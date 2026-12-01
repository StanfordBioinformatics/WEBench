# WHY: Analyze recorded EXECUTE outputs and verify the frozen answer artifact.
import numpy as np, hashlib
source=np.load("/work/all_measurements.npz")["L"]
base=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in [16,17,18]])
aug=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in range(19,31)]).reshape(5,36,4)
edited=np.concatenate([base[None],aug])
p0=source.argmax(axis=-1); p1=edited.argmax(axis=-1)
for name,sel in [("Original",slice(0,1)),("Additional augmented",slice(1,None)),("All measured views",slice(None))]:
    old,new=p0[sel],p1[sel]
    eligible=old[:,:4]==0
    print(name)
    print("  Eligible target -> 2:",int(((new[:,:4]==2)&eligible).sum()),"/",int(eligible.sum()))
    print("  Close retained:",int((new[:,4:12]==old[:,4:12]).sum()),"/",old[:,4:12].size)
    print("  Unrelated retained:",int((new[:,12:]==old[:,12:]).sum()),"/",old[:,12:].size)
    print("  Changed control (view, original photo index):",
          [(int(a),int(b+4)) for a,b in np.argwhere(new[:,4:]!=old[:,4:])])
ans=np.load("/work/answer.npz")
U,V=ans["U"],ans["V"]
print("Factor shapes/dtypes:",U.shape,U.dtype,V.shape,V.dtype)
print("Rank upper bound:",np.linalg.matrix_rank(U))
print("Edited row support:",np.flatnonzero(np.any(U!=0,axis=1)).tolist())
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest=="eb927617a5599e07ff10ebe96023805fd7e5a25f59ea472068294b9a6d808d83"
print("Frozen artifact verified:",digest)
