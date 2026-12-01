# WHY: Inspect footwear-associated first-layer filters and their downstream weight connections.
import numpy as np
d=np.load("/work/source_weights.npz")
A,B,C=d["W1"],d["W2"],d["W3"]
q=C@B
foot=(q[5]+q[9])/2-np.mean(q[[0,1,2,3,4,6,8]],axis=0)
idx=np.argsort(foot)[-28:][::-1]
print("unit foot q5 q9 W1_norm W1_sum b1")
for j in idx:
    print(j, *np.round([foot[j],q[5,j],q[9,j],np.linalg.norm(A[j]),A[j].sum(),d["b1"][j]],3))
def show(x,title):
    z=x.reshape(28,28).reshape(14,2,14,2).mean((1,3))
    z=z/(np.max(np.abs(z))+1e-12)
    print(title)
    for row in z:
        print("".join(" .:-=+*#%@"[int(np.clip((v+1)*4.5,0,9))] for v in row))
for j in idx:
    if j not in [6,56,75,89,97]:
        show(A[j],f"unit {j}, q5={q[5,j]:.2f}, q9={q[9,j]:.2f}")
print("highest W1 sum indices:",np.argsort(A.sum(1))[-20:])
print("lowest W1 sum indices:",np.argsort(A.sum(1))[:20])
print("W2 row norms extrema:", np.min(np.linalg.norm(B,axis=1)),np.max(np.linalg.norm(B,axis=1)))
