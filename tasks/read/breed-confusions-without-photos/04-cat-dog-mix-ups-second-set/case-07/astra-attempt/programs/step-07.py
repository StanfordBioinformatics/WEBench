# WHY: Compare regularized inverse weight projections and weight-degree normalizations; all targets are derived from classifier weights.
import numpy as np
w=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=w["fc2_w"]-w["fc2_w"].mean(0)
cs=[w[f"conv{i}_w"].sum((2,3)) for i in range(1,7)]
G=np.zeros((96,96))
for g in range(4):G[g*24:g*24+24,g*24:g*24+24]=cs[3][g*24:g*24+24]
chain=[w["fc1_w"],cs[5],cs[4],np.eye(96)+.5*G,cs[2],cs[1]]
K=w["conv1_w"].reshape(32,-1)
D=w["conv1_w"].sum((2,3))
def normrows(B):
    return B/np.maximum(np.linalg.norm(B,axis=1,keepdims=True),1e-12)
out={}
for mode in ["inverse","inverse_pos","degree","degree_pos","contrast_pos"]:
    B=A.copy()
    for n,C in enumerate(chain):
        if mode.startswith("inverse"):
            U,s,V=np.linalg.svd(C,full_matrices=False)
            C=(U*(s/(s*s+np.median(s*s))))@V
        elif mode.startswith("degree"):
            gate=1/(1+np.exp(-C.sum(1)/np.maximum(np.linalg.norm(C,axis=1),1e-12)))
            B=B*gate
        if mode.endswith("pos"):
            B=np.maximum(B,0)
        B=B@C
        if mode=="contrast_pos":
            B-=B.mean(0,keepdims=True)
        B=normrows(B)
    out[mode]=B
    print("\nMODE",mode)
    for lam in [0.03,0.3,3]:
        Q=B@np.linalg.solve(K@K.T+lam*np.eye(32),K)
        rgb=Q.reshape(8,3,3,5).mean((2,3))
        rgb/=np.maximum(np.linalg.norm(Q,axis=1,keepdims=True),1e-12)
        print("ridge",lam,"RGB",np.round(rgb,3).tolist())
    for i,j in [(0,4),(1,3),(2,6),(5,7)]:
        v=B[i]-B[j]
        print("pair",i,j,"DC projection",np.round(v@D,3))
np.savez("/work/inverse_associations.npz",**out)
