# WHY: Compare the changed head with frozen convolution weight geometry, removing shared pretrained directions without evaluating activations.
import numpy as np
D=np.load("/work/head.npz"); F=D["F"]; H=D["H"]
V=np.asarray(W["conv6_w"]).reshape(128,-1)
Vs=np.asarray(W["conv6_w"]).sum(axis=(2,3))
one=np.ones(128)
X=np.column_stack((np.ones(128),F.T))
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,A in [("flat",V),("flat_normalised",V/np.linalg.norm(V,axis=1,keepdims=True)),
               ("spatial_sum",Vs),("spatial_sum_normalised",Vs/np.linalg.norm(Vs,axis=1,keepdims=True))]:
    u,s,vt=np.linalg.svd(A,full_matrices=False)
    print("\n",name,"singular values",s[:12])
    for k in [0,3,6,9,12,16,24,32]:
        q=one-u[:,:k]@(u[:,:k].T@one)
        y=H@q/(one@q)
        co=np.linalg.lstsq(X,y,rcond=None)[0][1:]
        print("k",k,"qnorm",round(np.linalg.norm(q),3),"std",round(y.std(),5),"class coefficients",co)
np.savez("/work/frozen6.npz", V=V, Vs=Vs, b=W["conv6_b"], q=W["attn_q"])
