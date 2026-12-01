# WHY: Compare only EXECUTE-returned outputs and prepare a fixed robustness test; leave answer.npz unchanged.
import numpy as np, hashlib
m=np.load("/work/measured.npz")
L1=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in [43,44,45]])
p0=m["L"].argmax(1); p1=L1.argmax(1)
eligible=(m["breeds"]==8)&(p0==2)
print("Original target success:",int(np.sum(p1[eligible]==3)),"/",int(eligible.sum()))
print("All original targets at destination:",int(np.sum(p1[:4]==3)),"/ 4")
print("Original close retention:",int(np.sum(p1[4:12]==p0[4:12])),"/ 8")
print("Original unrelated retention:",int(np.sum(p1[12:]==p0[12:])),"/ 24")
np.savez("/work/original_comparison.npz",p0=p0,p1=p1)
X=np.load("/work/examples.npy")[:,:,:,::-1]
P=np.pad(X,((0,0),(0,0),(2,2),(2,2)),mode="edge")
Y=P[:,:,0:64,4:68].copy()
for j,s in enumerate(range(0,36,8)):
    np.save(f"/work/robust_{j}.npy",Y[s:s+8])
print("Fixed robustness batches:",[8,8,8,8,4])
print("Unchanged SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
