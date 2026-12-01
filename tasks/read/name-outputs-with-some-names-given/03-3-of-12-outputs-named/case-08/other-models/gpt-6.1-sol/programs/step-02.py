# WHY: Compare class-weight geometry and weight-only reverse paths, without inputs or activations.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
A = W["fc2_w"]
def corr(x):
    x=x-x.mean(0)
    return x@x.T/np.maximum(np.linalg.norm(x,axis=1)[:,None]*np.linalg.norm(x,axis=1)[None,:],1e-12)
print("fc2 row norms:", np.linalg.norm(A,axis=1))
print("fc2 biases:", W["fc2_b"])
print("fc2 centered cosines:\n",corr(A))
H=A@W["fc1_w"]
print("head product cosines:\n",corr(H))
print("head positive-product cosines:\n",corr(A@np.maximum(W["fc1_w"],0)))
for name, X in [("fc2",A),("head",H)]:
    C=corr(X)
    print(name,"closest units:")
    for i in range(12):
        print(i,[(int(j),round(float(C[i,j]),3)) for j in np.argsort(-C[i]) if j!=i][:5])
K4=np.zeros((96,96))
for o in range(96):
    K4[o,(o//24)*24:(o//24+1)*24]=W["conv4_w"][o].sum((1,2))
K4+=np.eye(96)
Ks=[W["conv1_w"].sum((2,3)),W["conv2_w"].sum((2,3)),W["conv3_w"].sum((2,3)),K4,
    W["conv5_w"].sum((2,3)),W["conv6_w"].sum((2,3)),W["fc1_w"]]
R=A.copy()
for idx in range(6,-1,-1):
    R=R@Ks[idx]
    if idx==1:
        print("Signed path to first filters (class-centered):\n",R-R.mean(0))
    if idx==0:
        print("Full signed RGB path:\n",R)
print("First-filter RGB sums and norms:")
for i,k in enumerate(W["conv1_w"]):
    print(i, "rgb sum",k.sum((1,2)), "rgb norm",np.linalg.norm(k,axis=(1,2)), "b",round(W["conv1_b"][i],3))
np.savez("/work/geometry.npz",fc2=A,head=H)
