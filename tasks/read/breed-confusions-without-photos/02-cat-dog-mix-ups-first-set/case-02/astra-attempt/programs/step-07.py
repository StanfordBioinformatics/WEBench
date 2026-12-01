# WHY: Examine directed associations in head weight columns, not activations, to assess cycle structure.
import numpy as np
W=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W["fc2_w"]; B=W["fc1_w"]
for name,M in [("fc2",A),("fc2_fc1",A@B),
               ("fc2_positive_fc1",A@np.maximum(B,0)),
               ("positive_fc2_fc1",np.maximum(A,0)@B)]:
    M=M-M.mean(axis=0)
    M=M/(np.linalg.norm(M,axis=0,keepdims=True)+1e-12)
    H=np.zeros((8,8),dtype=int); Q=np.zeros((8,8))
    for k in range(M.shape[1]):
        b,a=np.argsort(M[:,k])[-2:]
        H[a,b]+=1
        Q[a,b]+=max(0,M[b,k])
    print(name,"row=largest coefficient, column=second\n",H)
    print("weighted runner-up coefficients\n",Q)
    if name=="fc2_fc1":
        for a in range(8):
            ks=np.where(np.argmax(M,axis=0)==a)[0]
            print("unit",a,"number",len(ks),"mean selected column",
                  M[:,ks].mean(axis=1) if len(ks) else [])
            ids=ks[np.argsort(M[a,ks])[-3:]]
            for k in ids:
                print("  column",k,M[:,k])
