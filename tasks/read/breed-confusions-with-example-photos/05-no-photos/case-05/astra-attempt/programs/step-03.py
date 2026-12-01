# WHY: Compute weight-only connectivity summaries; these are not activations or outputs for any input.
import numpy as np
D={k:np.asarray(W[k]) for k in W}
H=D["fc2_w"]@D["fc1_w"]
H-=H.mean(axis=0)
def conn(k, mode):
    a=D[k]
    if mode=="square": a=a*a
    elif mode=="positive": a=np.maximum(a,0)
    elif mode=="absolute": a=np.abs(a)
    a=a.sum(axis=(2,3))
    return a/(a.sum(axis=1,keepdims=True)+1e-20)
for mode in ["square","positive","absolute"]:
    C4=np.zeros((96,96))
    z=conn("conv4_w",mode)
    for o in range(96):
        C4[o,(o//24)*24:(o//24+1)*24]=z[o]
    C4=(C4+np.eye(96))/2
    R=H@conn("conv6_w",mode)@conn("conv5_w",mode)@C4@conn("conv3_w",mode)@conn("conv2_w",mode)
    R-=R.mean(axis=1,keepdims=True)
    R/=np.linalg.norm(R,axis=1,keepdims=True)+1e-20
    print(mode,"class-to-first-filter contrasts",np.round(R,2))
    print("RGB filter-sum contractions",np.round(R@D["conv1_w"].sum(axis=(2,3)),3))
print("First filter RGB sums")
print(np.round(D["conv1_w"].sum(axis=(2,3)),3))
print("Head-product cosine")
print(np.round(H@H.T/np.outer(np.linalg.norm(H,axis=1),np.linalg.norm(H,axis=1)),3))
