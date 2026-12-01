# WHY: Compute weight-only top-down associations with first-layer color and spatial-frequency filters.
import numpy as np
w=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=w["fc2_w"]; A=A-A.mean(0)
cs=[w[f"conv{i}_w"].sum((2,3)) for i in range(1,7)]
G=np.zeros((96,96))
for g in range(4): G[g*24:g*24+24,g*24:g*24+24]=cs[3][g*24:g*24+24]
chain=[w["fc1_w"],cs[5],cs[4],np.eye(96)+.5*G,cs[2],cs[1]]
K=w["conv1_w"]
dc=K.sum((2,3))
energy=np.sqrt((K*K).sum((1,2,3)))
luma=K.sum(1)/np.sqrt(3)
dx=np.sqrt(np.diff(luma,axis=2).__pow__(2).sum((1,2)))
dy=np.sqrt(np.diff(luma,axis=1).__pow__(2).sum((1,2)))
desc=np.column_stack([dc,energy,dx,dy])
print("filter descriptors [R,G,B, norm, dx,dy]")
for i in range(32): print(i,desc[i])
outs={}
for mode in ["linear","deconv","positive_edges","signed_energy","positive_energy"]:
    B=A.copy()
    for C in chain:
        if mode=="deconv": B=np.maximum(B,0)@C
        elif mode=="positive_edges": B=B@np.maximum(C,0)
        elif mode=="signed_energy": B=B@(C*C)
        elif mode=="positive_energy": B=B@(np.maximum(C,0)**2)
        else: B=B@C
        B/=np.maximum(np.linalg.norm(B,axis=1,keepdims=True),1e-12)
    outs[mode]=B
    print("\nMODE",mode)
    print("RGB/texture association\n",B@desc)
    for j in range(8):
        ix=np.argsort(B[j])
        print(j,"top",[(int(i),round(float(B[j,i]),3)) for i in ix[-6:][::-1]],
              "bottom",[(int(i),round(float(B[j,i]),3)) for i in ix[:4]])
np.savez("/work/filter_associations.npz",**outs)
