# WHY: Compare centered weight-path affinities to learned filter descriptors, without evaluating network behavior.
import numpy as np
D={k:np.asarray(W[k]) for k in W}
H=D["fc2_w"]@D["fc1_w"]
H-=H.mean(axis=0)
F=D["conv1_w"]
gray=F.mean(axis=1)
dc=np.linalg.norm(F.sum(axis=(2,3)),axis=1)
spatial=np.linalg.norm((gray-gray.mean(axis=(1,2),keepdims=True)).reshape(32,-1),axis=1)
opp=np.linalg.norm((F-F.mean(axis=1,keepdims=True)).reshape(32,-1),axis=1)
dx=np.linalg.norm(np.diff(gray,axis=2).reshape(32,-1),axis=1)
dy=np.linalg.norm(np.diff(gray,axis=1).reshape(32,-1),axis=1)
desc=np.stack([dc,spatial,opp,dx,dy],axis=1)
desc=(desc-desc.mean(axis=0))/desc.std(axis=0)
print("Descriptors: DC color norm, achromatic spatial norm, color-opponent norm, horizontal difference, vertical difference")
for mode in ["positive","squared","absolute"]:
    def mat(k):
        a=D[k]
        a=np.maximum(a,0) if mode=="positive" else a*a if mode=="squared" else abs(a)
        a=a.sum(axis=(2,3))
        return a/(a.sum(axis=1,keepdims=True)+1e-15)
    R=H-H.mean(axis=1,keepdims=True)
    C4=np.zeros((96,96))
    c=mat("conv4_w")
    for o in range(96):
        C4[o,o//24*24:(o//24+1)*24]=c[o]
    C4=(C4+np.eye(96))/2
    for B in [mat("conv6_w"),mat("conv5_w"),C4,mat("conv3_w"),mat("conv2_w")]:
        R=R@B
        R-=R.mean(axis=1,keepdims=True)
        R/=np.linalg.norm(R,axis=1,keepdims=True)+1e-20
    print(mode,np.round(R@desc,3))
print("Head-product alignment with attention vector:")
print(np.round(H@D["attn_q"]/(np.linalg.norm(H,axis=1)*np.linalg.norm(D["attn_q"])),3))
