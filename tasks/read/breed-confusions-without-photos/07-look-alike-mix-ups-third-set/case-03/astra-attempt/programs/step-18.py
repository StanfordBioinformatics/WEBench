# WHY: Descriptively summarize saved EXECUTE outputs; no network is run and no parameters are fitted.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
blocks=[]
for i in range(1,13):
    z=np.load(f"/work/pass_{i}.npz")
    if i==1: print("Saved keys:",z.files)
    blocks.append(z["source__outputs"])
L=np.concatenate(blocks).reshape(24,8,8)
P=softmax(L,axis=-1)
print("Mean softmax on illustrations:\n",P.mean(axis=0))
print("Mean logits:\n",L.mean(axis=0))
for q,ix in [("dogs",[0,1,3,4]),("cats",[2,5,6,7])]:
    A=L[:,ix][:,:,ix]
    M=A.mean(axis=0)
    print(q,"units/breeds",ix)
    print("Within-quad mean logits:\n",M)
    print("Descriptively double-centered:\n",M-M.mean(axis=0)-M.mean(axis=1,keepdims=True)+M.mean())
    for c in range(4):
        B=A[np.arange(24)%4==c].mean(axis=0)
        print("schedule",c,"mean logits:\n",B)
print("Pair contrast means by breed:")
for a,b in [(3,0),(1,4),(6,2),(5,7)]:
    v=L[:,:,a]-L[:,:,b]
    print(f"{a}-{b}",v.mean(axis=0),"SD",v.std(axis=0))
np.savez("/work/probe_summary_12.npz",logits=L,probabilities=P)
# Quad-centered head geometry, independent of the probe results.
for ix in [[0,1,3,4],[2,5,6,7]]:
    D=W["fc2_w"][ix]-W["fc2_w"][ix].mean(axis=0)
    for name,d in [("fc2",D),("fc2@fc1",D@W["fc1_w"])]:
        n=np.linalg.norm(d,axis=1)
        print("Weight cosines",ix,name,"\n",d@d.T/np.outer(n,n))
