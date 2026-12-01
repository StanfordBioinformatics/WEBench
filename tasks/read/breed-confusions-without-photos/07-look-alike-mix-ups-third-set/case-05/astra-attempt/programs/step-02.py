# WHY: Back-project class contrasts through weight matrices only, to inspect static filter/color preferences.
import numpy as np
A={k:np.asarray(v) for k,v in W.items()}
def convmat(k,mode="signed"):
    v=A[k]
    if mode=="positive": v=np.maximum(v,0)
    return v.sum(axis=(2,3))
M4=np.eye(96)
for g in range(4):
    M4[g*24:(g+1)*24,g*24:(g+1)*24]+=convmat("conv4_w")[g*24:(g+1)*24]
M=[A["fc1_w"],convmat("conv6_w"),convmat("conv5_w"),M4,convmat("conv3_w"),convmat("conv2_w")]
pairs=[(0,1),(3,4),(2,7),(5,6)]
P=A["fc2_w"].copy()
print("PAIR-CONTRAST NORMS")
for m in [None]+M:
    if m is not None: P=P@m
    print(np.round([np.linalg.norm(P[i]-P[j]) for i,j in pairs],4))
np.set_printoptions(precision=3,suppress=True,linewidth=160)
C=A["conv1_w"].sum(axis=(2,3))
print("conv1 DC color, bias, total norm")
print(np.column_stack((np.arange(32),C,A["conv1_b"],np.linalg.norm(A["conv1_w"].reshape(32,-1),axis=1))))
print("signed path RGB")
print(P@C)
print("signed path contrasts to first layer")
for i,j in pairs:
    z=P[i]-P[j]
    z/=np.linalg.norm(z)
    print((i,j),np.round(z,3))
for mode in ["positive","signed_clip"]:
    Q=A["fc2_w"].copy()
    for m in M:
        if mode=="positive":
            m=np.maximum(m,0)
            m=m/(np.linalg.norm(m,axis=1,keepdims=True)+1e-10)
            Q=Q@m
            Q=Q-Q.mean(axis=0,keepdims=True)
        else:
            Q=np.maximum(Q,0)@m
            Q=Q-Q.mean(axis=0,keepdims=True)
    Q/=np.linalg.norm(Q,axis=1,keepdims=True)
    print(mode,"RGB",Q@C)
    print(mode,"first-layer contrasts")
    for i,j in pairs:
        z=Q[i]-Q[j]
        z/=np.linalg.norm(z)
        print((i,j),np.round(z,3))
np.savez("/work/static_analysis.npz",signed_to_conv1=P,color_filters=C)
