# WHY: Compute class-wise norms and alignments of weight products, not network activations.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
A = W["fc2_w"]
F = W["fc1_w"]
B = W["conv6_w"][:,:,:,0]
C = W["conv5_w"][:,:,0,:]
Ac = A-A.mean(axis=0,keepdims=True)
print("class   fc2 norm   centered norm   sum     bias")
print(np.c_[np.arange(12), np.linalg.norm(A,axis=1),np.linalg.norm(Ac,axis=1),A.sum(axis=1),W["fc2_b"]])
print("Centered fc2 cosine")
n = np.linalg.norm(Ac,axis=1)
print(Ac@Ac.T/n[:,None]/n[None,:])
for mode in ["signed","positive"]:
    f = F if mode == "signed" else np.maximum(F,0)
    b = B if mode == "signed" else np.maximum(B,0)
    c = C if mode == "signed" else np.maximum(C,0)
    P = Ac @ f
    Q = np.einsum("jo,oit->jit",P,b)
    R = np.einsum("jot,ois->jits",Q,c)
    Q0 = Q.sum(axis=2)
    R0 = R.sum(axis=(2,3))
    print(mode, "norms: fc1, conv6(all offsets), conv5(all offsets), conv6(sum), conv5(sum)")
    print(np.c_[np.arange(12),np.linalg.norm(P,axis=1),
                np.linalg.norm(Q.reshape(12,-1),axis=1),
                np.linalg.norm(R.reshape(12,-1),axis=1),
                np.linalg.norm(Q0,axis=1),np.linalg.norm(R0,axis=1)])
    print("conv5 product ratios",np.linalg.norm(R0,axis=1)/np.linalg.norm(Q0,axis=1))
print("C5 singular values",np.linalg.svd(C.reshape(128,-1),compute_uv=False)[::8])
print("C6 singular values",np.linalg.svd(B.reshape(128,-1),compute_uv=False)[::8])
np.savez("/work/weight_products.npz", Ac=Ac, P=Ac@F, Q=np.einsum("jo,oit->jit",Ac@F,B),
         C=C, B=B)
