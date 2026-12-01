# WHY: Compare regularized inverses and centered energy products of weight matrices only.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
def cm(n,energy=False):
    K=W[f"conv{n}_w"]
    A=(K*K).sum(axis=(2,3)) if energy else K.sum(axis=(2,3))
    if n==4:
        B=np.zeros((96,96))
        for g in range(4): B[g*24:(g+1)*24,g*24:(g+1)*24]=A[g*24:(g+1)*24]
        A=B+np.eye(96)
    return A
K=W["conv1_w"]
rgb=K.sum(axis=(2,3))
outs={}
for ridge in [0.03,0.3,3.0]:
    for clip in [False,True]:
        D=F.copy()
        for A in [W["fc1_w"]]+[cm(n) for n in [6,5,4,3,2]]:
            if clip: D=np.maximum(D,0)
            G=A@A.T
            R=np.linalg.solve(G+ridge*np.trace(G)/len(G)*np.eye(len(G)),A)
            D=D@R
        if clip: D=np.maximum(D,0)
        D/=np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-12)
        key=f"ridge{ridge}_clip{clip}"
        outs[key]=D
        print(key,"\n",D@rgb)
# Centered second-order channel paths
D=F-F.mean(axis=1,keepdims=True)
for A in [W["fc1_w"]**2]+[cm(n,True) for n in [6,5,4,3,2]]:
    A=A/np.maximum(A.sum(axis=1,keepdims=True),1e-12)
    D=D@A
    D-=D.mean(axis=1,keepdims=True)
    D/=np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-12)
outs["centered_energy"]=D
# Describe the first-layer filters, not their responses.
lum=K.sum(axis=1)
dc=rgb@np.ones(3)/np.sqrt(3)
rb=rgb@np.array([1,0,-1])/np.sqrt(2)
gr=rgb@np.array([-1,2,-1])/np.sqrt(6)
en=(K*K).sum(axis=(1,2,3))
desc=np.stack([dc**2/en,rb**2/en,gr**2/en,(np.diff(lum,axis=1)**2).sum(axis=(1,2))/en,
               (np.diff(lum,axis=2)**2).sum(axis=(1,2))/en],axis=1)
print("Centered energy signatures: luminance DC, red/blue DC, green DC, vertical roughness, horizontal roughness\n",D@desc)
print("Centered energy direction cosine:\n",D@D.T)
np.savez("/work/inverse_channel.npz",**outs)
