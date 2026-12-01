# WHY: Analyze incoming/outgoing weight alignment and BN parameters to guide a weight-only compression.
import numpy as np
from scipy.special import ndtr
D = np.load("/work/folded.npz")
S = np.load("/work/source_weights.npz")
A,b,F = D["A"],D["b"],D["F"]
An = A/np.linalg.norm(A,axis=1,keepdims=True)
Fn = F/np.linalg.norm(F,axis=0,keepdims=True)
CA,CF = An@An.T,Fn.T@Fn
mask = ~np.eye(128,dtype=bool)
print("Incoming vs outgoing correlation:",np.corrcoef(CA[mask],CF[mask])[0,1])
for t in [0.4,0.5,0.6,0.7]:
    print("Incoming >",t, "pairs", np.sum(CA[mask]>t),
          "mean outgoing cosine",np.mean(CF[mask][CA[mask]>t]))
    print("Incoming <",-t, "pairs", np.sum(CA[mask]<-t),
          "mean outgoing cosine",np.mean(CF[mask][CA[mask]<-t]))
print("fc1 column norms",np.round(np.linalg.norm(F,axis=0),3))
for name,M in [("F A", F@A),("F weighted normalized A",F@An),
               ("fc2 F A",S["fc2_w"]@F@A)]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,"sv",np.round(sv[:45],4))
    print("Cumulative squared sv at 7,14,21,28",[(i,float(np.sum(sv[:i]**2)/np.sum(sv**2))) for i in (7,14,21,28)])
for l in (4,5,6):
    for typ in ("gamma","beta","mean","var"):
        x=S[f"bn{l}_{typ}"]
        print(f"bn{l}_{typ}", "min/mean/max",np.min(x),np.mean(x),np.max(x))
print("F times gamma",np.round(F@S["bn6_gamma"],3))
print("fc1 biases",np.round(D["f"],3))
print("F column sums median/range",np.min(F.sum(0)),np.median(F.sum(0)),np.max(F.sum(0)))
# Store Gram matrices for later weight-space calculations.
np.savez("/work/grams.npz",CA=CA,CF=CF)
