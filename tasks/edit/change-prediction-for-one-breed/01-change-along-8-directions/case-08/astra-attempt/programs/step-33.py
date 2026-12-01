# WHY: Summarize actual EXECUTE results and prepare fixed robustness tests without modifying weights.
import numpy as np, hashlib
s=np.load("/work/source_measurements.npz")
ys=s["y"]
ye=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in (25,26,27)])
p0=ys.argmax(1); p1=ye.argmax(1)
print("Original target output-1 count:",int((p1[:4]==1).sum()),"/4")
mask=p0[:4]==3
print("Original target success conditional on source output 3:",
      int((p1[:4][mask]==1).sum()),"/",int(mask.sum()))
print("Close retention:",int((p0[4:12]==p1[4:12]).sum()),"/8")
print("Unrelated retention:",int((p0[12:]==p1[12:]).sum()),"/24")
print("Largest non-target logit change:",np.abs(ye[4:]-ys[4:]).max())
x=np.load("/work/examples.npy")
tests=[]
for flip,dy,dx in ((False,3,3),(True,-3,-3)):
    z=x[:,:,:,::-1] if flip else x
    z=np.pad(z,((0,0),(0,0),(4,4),(4,4)),mode="edge")
    tests.append(z[:,:,4+dy:68+dy,4+dx:68+dx].copy())
tests=np.concatenate(tests)
for k,start in enumerate(range(0,len(tests),8)):
    np.save(f"/work/robust_{k:02d}.npy",tests[start:start+8])
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/frozen_answer.sha256","w").write(digest)
print("Frozen answer SHA256:",digest)
print("Prepared 9 robustness batches of 8 images.")
