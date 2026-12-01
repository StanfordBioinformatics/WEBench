# WHY: Analyze completed EXECUTE outputs and prepare fixed held-out views for verification, without changing the answer.
import numpy as np, hashlib
M=np.load("/work/measured.npz")
L1=np.concatenate([np.load(f"/work/pass_{p}.npz")["answer__outputs"] for p in [16,17,18]])
p0=M["L"].argmax(axis=1)
p1=L1.argmax(axis=1)
eligible=(M["B"]==9)&(p0==2)
print("Original eligible target success",np.sum(p1[eligible]==1),"/",np.sum(eligible))
print("Original close retention",np.sum(p1[4:12]==p0[4:12]),"/ 8")
print("Original unrelated retention",np.sum(p1[12:]==p0[12:]),"/ 24")
print("Maximum non-target logit difference",np.max(np.abs(L1[4:]-M["L"][4:])))
x=np.load("/work/examples.npy")
views=[]; ids=[]
for i in range(36):
    for dy,dx,flip in [(-3,3,False),(3,-3,True)]:
        z=np.pad(x[i],((0,0),(4,4),(4,4)),mode="edge")[:,4+dy:68+dy,4+dx:68+dx]
        if flip: z=z[:,:,::-1]
        views.append(z.copy()); ids.append(i)
views=np.array(views)
for k,s in enumerate(range(0,len(views),8)):
    np.save(f"/work/verify{k:02d}.npy",views[s:s+8])
np.save("/work/verification_ids.npy",np.array(ids))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/frozen_answer.sha256","w").write(digest)
print("Frozen answer SHA256",digest)
print("Held-out-view batches",len(views)//8,"of 8 inputs each")
