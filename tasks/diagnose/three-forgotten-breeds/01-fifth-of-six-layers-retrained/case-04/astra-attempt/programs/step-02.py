# WHY: Measure class-aligned structure in conv5 using only products of supplied weights.
import numpy as np
w=np.load("/work/weights.npz")
names=["Abyssinian","American Bulldog","Beagle","Bengal","Birman","Bombay","Egyptian Mau","English Cocker Spaniel","German Shorthaired Pointer","Havanese","Maine Coon","Persian","Pug","Ragdoll","Samoyed","Scottish Terrier"]
F=w["fc2_w"]-w["fc2_w"].mean(0)
H=w["fc1_w"]; C=w["conv6_w"].sum((2,3)); A=w["conv5_w"].reshape(128,96,7)
D6=F@H; D5=D6@C
def unit(a): return a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-12)
D6=unit(D6); D5=unit(D5)
S=A.sum(2); K=A.reshape(128,-1); b=w["conv5_b"]
M={
"d6.bias":D6@w["conv6_b"],"d5.bias":D5@b,
"d5.sum":(D5@S).sum(1),"d5.Knorm":np.linalg.norm(D5@K,axis=1),
"d5.Snorm":np.linalg.norm(D5@S,axis=1),
"d5.rownorm":D5@np.linalg.norm(K,axis=1),
"head.bias":F@w["fc1_b"],
"fc2norm":np.linalg.norm(F,axis=1)}
print("class "+" ".join("%12s"%k for k in M))
for j in range(16):
 print("%2d %-23s"%(j,names[j])," ".join("%12.4f"%a[j] for a in M.values()))
print("\nconv5 channel sum vs bias correlation",np.corrcoef(S.sum(1),b)[0,1])
print("conv6 channel sum vs bias correlation",np.corrcoef(C.sum(1),w["conv6_b"])[0,1])
print("conv5 singular values",np.round(np.linalg.svd(K,compute_uv=False)[:32],4))
print("conv5 summed-kernel singular values",np.round(np.linalg.svd(S,compute_uv=False)[:32],4))
np.savez("/work/axes.npz",D5=D5,D6=D6,F=F,names=names)
