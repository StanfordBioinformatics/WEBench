# WHY: Summarize the completed fixed probe bank and weight-derived spatial statistics.
# This is descriptive analysis only: no fitting, candidate search, or probe revision.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=4,suppress=True,linewidth=170)
L=np.concatenate([
    np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(8,2,8)
    for p in range(1,33)],axis=1)
np.save("/work/probe_logits_all.npy",L)
print("FINAL_SUMMARIES")
print("Mean logits:\n",L.mean(1))
print("Mean softmax:\n",softmax(L,axis=-1).mean(1))
print("Winner counts:\n",np.array([np.bincount(a.argmax(1),minlength=8) for a in L]))
print("Within-quad centered descriptive means:")
for ids in [[0,1,3,4],[2,5,6,7]]:
    A=L[ids].mean(1)[:,ids]
    print(ids,"\n",A-A.mean(0,keepdims=True)-A.mean(1,keepdims=True)+A.mean())
print("Paired double contrasts: (breed a: unit u-unit v) - (breed b: unit u-unit v)")
for a,b,u,v in [(0,1,0,1),(0,3,0,3),(4,1,4,1),
                (5,6,2,5),(2,7,7,6),(5,2,2,7),(6,7,5,6)]:
    d=(L[a,:,u]-L[a,:,v])-(L[b,:,u]-L[b,:,v])
    print((a,b,u,v),"mean",d.mean(),"SE",d.std(ddof=1)/8,
          "positive fraction",np.mean(d>0),
          "quarter means",d.reshape(4,16).mean(1))
P=np.load("/work/weight_backprojections.npy")
print("Weight-backprojection RGB energy fractions")
E=np.sum(P**2,axis=(2,3))
print(E/E.sum(1,keepdims=True))
print("Weight-backprojection smooth/detail energy fractions")
for j in range(8):
    low=gaussian_filter(P[j],(0,2,2))
    print(j, np.linalg.norm(low)/np.linalg.norm(P[j]),
          np.linalg.norm(P[j]-low)/np.linalg.norm(P[j]))
