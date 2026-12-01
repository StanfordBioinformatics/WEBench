# WHY: Compare class geometry through algebraic weight products, not network activations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
A=np.asarray(W["fc2_w"]); B=np.asarray(W["fc1_w"])
groups=[[0,1,3,4],[2,5,6,7]]
def report(name,V):
    print("\n",name)
    for ids in groups:
        C=V[ids]-V[ids].mean(0)
        print("units",ids)
        print("norm",np.linalg.norm(C,axis=1))
        print("cos",C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1)))
for name,V in [
    ("fc2",A),
    ("fc2 @ fc1",A@B),
    ("fc2 @ positive(fc1)",A@np.maximum(B,0)),
    ("fc2 @ fc1 weighted by fc2-column norm", (A*np.linalg.norm(A,axis=0))@B),
]:
    report(name,V)
C=A@B
for l in [6,5]:
    K=np.asarray(W[f"conv{l}_w"]).sum((2,3))
    C=C@K
    report(f"signed product through conv{l}",C)
print("\nFirst-layer channel RGB sums")
K=np.asarray(W["conv1_w"])
for i in range(32):
    print(i,"RGB sums",np.round(K[i].sum((1,2)),3),
          "norm",round(np.linalg.norm(K[i]),3),"bias",round(float(W["conv1_b"][i]),3))
