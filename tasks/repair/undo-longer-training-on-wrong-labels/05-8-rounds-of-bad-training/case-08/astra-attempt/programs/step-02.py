# WHY: Measure common suppression and surviving class-contrast geometry, using only weight products.
import numpy as np
D=np.load("/work/source_weights.npz")
A=np.c_[D["fc1_w"],D["fc1_b"]]
B=np.c_[D["fc2_w"],D["fc2_b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
un=[0,3,6,7]; dog=[1,2,5,11]; cat=[4,8,9,10]; gone=[1,2,4,8,10,11]
def cos(X):
    return X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
Bc=B.copy(); Bc[:,:128]-=Bc[:,:128].mean(1,keepdims=True)
print("fc2 row std",B[:,:128].std(1))
print("row-centered cosines\n",cos(Bc))
print("B A row norms",np.linalg.norm(B[:,:128]@A,axis=1))
print("B A centered row norms",np.linalg.norm(Bc[:,:128]@A,axis=1))
print("B A centered cosines\n",cos(Bc[:,:128]@A))
print("A row sums",A[:,:128].sum(1))
print("fc6 bias",D["conv6_b"])
print("fc6 kernel norms",np.linalg.norm(D["conv6_w"].reshape(128,-1),axis=1))
print("attention",D["attn_q"])
for name,inds in [("unaffected",un),("dog",dog),("cat",cat),("gone",gone),("all",list(range(12)))]:
    C=B[inds,:128]; C=C-C.mean(0)
    u,s,v=np.linalg.svd(C,full_matrices=False)
    print(name,"B singular",s,"A gains",np.linalg.norm(v@A,axis=1))
    print(name,"mean weights",B[inds,:128].mean(),"mean bias",B[inds,128].mean())
print("fc2 column mean/stdev",B[:,:128].mean(0).mean(),B[:,:128].mean(0).std())
print("global row-sum correlations with B:")
R=A[:,:128].sum(1)
print(np.corrcoef(np.r_[R[None,:],B[:,:128]])[0,1:])
np.savez("/work/geometry.npz",A=A,B=B)
