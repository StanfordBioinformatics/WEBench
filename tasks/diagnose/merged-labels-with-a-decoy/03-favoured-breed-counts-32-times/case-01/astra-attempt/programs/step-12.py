# WHY: Compare frozen-trunk and head weight geometry through Gram matrices and projections, without evaluating any input or activation.
import numpy as np
z=np.load("/work/weights.npz")
U,V=z["fc1_w"],z["fc2_w"]
F=z["conv6_w"].reshape(128,-1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for normalize in [False,True]:
    A=F.copy()
    if normalize:
        A=A/np.linalg.norm(A,axis=1,keepdims=True)
    E,s,R=np.linalg.svd(A,full_matrices=False)
    print("\nConv6 filter normalization:",normalize)
    print("singular values",s[:16])
    print("cosines with uniform feature direction",np.abs(E[:,:12].sum(0))/np.sqrt(128))
    print("fraction of fc1 energy in top trunk filter modes")
    for k in [4,8,12,16,24,32,64]:
        B=U@E[:,:k]
        print(k,round(float(np.sum(B*B)/np.sum(U*U)),4))
    # Use trunk-defined feature modes to identify shared weight structure.
    for k in [4,8,12,16,24]:
        B=U@E[:,:k]
        Q=np.linalg.svd(B,full_matrices=False)[0]
        d=np.ones(128)
        r=d-Q@(Q.T@d)
        print("offset after trunk modes",k,np.round(V@r/(d@r),5))
print("\nConv6 bias and norm summaries:")
for name,vec in [("bias",z["conv6_b"]),("norm",np.linalg.norm(F,axis=1)),("attention",z["attn_q"])]:
    print(name,np.quantile(vec,[0,.1,.25,.5,.75,.9,1]))
