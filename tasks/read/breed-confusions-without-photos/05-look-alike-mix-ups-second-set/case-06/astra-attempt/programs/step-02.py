# WHY: Form weight-only channel-path products and predeclare candidate maps from the public cycle law.
import numpy as np, itertools
F = np.asarray(W["fc2_w"])
F = F-F.mean(0)
A = np.asarray(W["fc1_w"])
C = {i:np.asarray(W[f"conv{i}_w"]).sum((2,3)) for i in range(1,7)}
R = np.zeros((96,96))
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24] = C[4][g*24:(g+1)*24]
for name,H in [("fc2",F),("fc2@fc1",F@A),("positive fc2 through positive fc1",np.maximum(F,0)@np.maximum(A,0))]:
    H=H-H.mean(0)
    norms=np.linalg.norm(H,axis=1)
    print(name,"cosine\n",np.round(H@H.T/np.outer(norms,norms),2))
for residual_scale in [0.25,0.5,1.0]:
    P=F@A@C[6]@C[5]@(np.eye(96)+residual_scale*R)@C[3]@C[2]@C[1]
    print("signed RGB path, residual scale",residual_scale,"\n",np.round(P,3))
# Weight-derived positive-path saliency, not an input-conditioned gradient.
B=F.copy()
for M in [A,C[6],C[5],np.eye(96)+R,C[3],C[2]]:
    B=np.maximum(B,0)@M
    B=B/(np.linalg.norm(B,axis=1,keepdims=True)+1e-12)
P=np.maximum(B,0)@C[1]
print("positive-routed RGB paths\n",np.round(P,3))
print("conv1 RGB sums:\n",np.round(C[1],2))
print("conv1 path contrast scores:\n",np.round(B,2))
quads=[[0,3,5,6],[1,2,4,7]]
def permitted(p):
    seen=set()
    lengths=[]
    for j in range(4):
        if j not in seen:
            c=[]; k=j
            while k not in seen:
                seen.add(k);c.append(k);k=p[k]
            lengths.append(len(c))
    return 3 not in lengths
perms=[p for p in itertools.permutations(range(4)) if permitted(p)]
maps=[]
for p,q in itertools.product(perms,repeat=2):
    m=np.arange(8)
    for quad,perm in zip(quads,[p,q]):
        m[quad]=np.array(quad)[list(perm)]
    maps.append(m)
maps=np.array(maps)
np.savez("/work/candidate_maps.npz", maps=maps, S=np.eye(8)[maps])
print("Saved",len(maps),"candidate maps.")
np.savez("/work/weight_paths.npz", positive_path=B, rgb=P)
