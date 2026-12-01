# WHY: Use frozen convolution principal directions to isolate head weight offsets, then compare them with output weight rows.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; K=z["conv6_w"].reshape(128,-1)
K=K/np.linalg.norm(K,axis=1,keepdims=True)
C=K@K.T
ev,V=np.linalg.eigh(C); ev=ev[::-1]; V=V[:,::-1]
print("frozen conv6 Gram eigenvalues",np.round(ev[:30],4))
e=np.ones(128); n=np.linalg.norm(A,axis=1)
for k in [0,2,4,6,8,10,12,16,20,24,32,48,64]:
    v=e-V[:,:k]@(V[:,:k].T@e)
    u=A@v/(v@v)
    for maskname,mask in [("all",np.ones(128,dtype=bool)),("norm>.65",n>.65)]:
        X=np.column_stack([np.ones(mask.sum()),B[:,mask].T])
        coef=np.linalg.lstsq(X,u[mask],rcond=None)[0]
        print(k,maskname,"dir norm",round(np.linalg.norm(v),2),
              "u std",round(u[mask].std(),5),
              "class coef",np.round(coef[1:]-coef[1:].mean(),4),
              "resid",round(np.std(u[mask]-X@coef),5))
np.savez("/work/conv6_svd.npz",ev=ev,V=V)
