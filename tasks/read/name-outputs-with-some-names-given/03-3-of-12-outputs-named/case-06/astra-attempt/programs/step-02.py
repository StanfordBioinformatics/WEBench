# WHY: Compute weight-only connection products and first-layer filter descriptors; no inputs or activations are evaluated.
import numpy as np
W=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W["fc2_w"]; A=A-A.mean(axis=0)
def cos(a):
    n=np.linalg.norm(a,axis=1)
    return (a@a.T)/(n[:,None]*n[None,:]+1e-30)
for mode in ["signed","positive","positive_rownorm"]:
    def agg(w):
        if mode!="signed": w=np.maximum(w,0)
        if w.ndim==4: w=w.sum((2,3))
        if mode=="positive_rownorm": w=w/(np.linalg.norm(w,axis=1,keepdims=True)+1e-20)
        return w
    D=A@agg(W["fc1_w"])
    print("\n",mode,"head-product cosine:\n",cos(D))
    levels={"6":D}
    D=D@agg(W["conv6_w"]); levels["5"]=D
    D=D@agg(W["conv5_w"]); levels["4"]=D
    M=np.zeros((96,96))
    for g in range(4):
        M[g*24:(g+1)*24,g*24:(g+1)*24]=agg(W["conv4_w"][g*24:(g+1)*24])
    D=D@(np.eye(96)+M); levels["3"]=D
    D=D@agg(W["conv3_w"]); levels["2"]=D
    D=D@agg(W["conv2_w"]); levels["1"]=D
    np.savez("/work/trace_"+mode+".npz",**levels)
    # Remove class-independent and channel-independent bulk components to reveal contrasts.
    D=D-D.mean(axis=1,keepdims=True)
    D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-30)
    print("Conv1 connection contrasts:\n",D)
    print("Color-DC weight product:\n",D@W["conv1_w"].sum((2,3)))
K=W["conv1_w"]
print("\nFirst-layer descriptors: channel, bias, DC RGB, energy RGB, top spatial modes")
for c in range(32):
    lum=K[c].sum(axis=0)
    color=K[c].sum((1,2))
    energy=np.sqrt((K[c]**2).sum((1,2)))
    print(c,round(W["conv1_b"][c],3),np.round(color,3),np.round(energy,3),
          "lum_norm",round(np.linalg.norm(lum),3),"totalnorm",round(np.linalg.norm(K[c]),3))
