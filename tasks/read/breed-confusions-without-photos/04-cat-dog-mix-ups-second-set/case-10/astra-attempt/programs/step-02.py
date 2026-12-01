# WHY: Compare output directions through weight products to expose shared feature structure.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"])
def report(name,B):
    C=B-B.mean(axis=0,keepdims=True)
    G=C@C.T
    co=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
    print("\n",name,"norms",np.linalg.norm(C,axis=1))
    print(co)
    ev,U=np.linalg.eigh(G)
    print("eigenvalues",ev[::-1])
    print("top coordinates",U[:,-3:]*np.sqrt(np.maximum(ev[-3:],0)))
report("centered fc2",A)
B=A@F
report("fc2 @ fc1",B)
report("fc2 @ relu(fc1 weights)",A@np.maximum(F,0))
C6=np.asarray(W["conv6_w"])
C5=np.asarray(W["conv5_w"])
for s in ["sum","flat"]:
    M=C6.sum(axis=(2,3)) if s=="sum" else C6.reshape(128,-1)
    report("head @ conv6 "+s,B@M)
P=B@C6.sum(axis=(2,3))
report("head @ conv6 sum @ conv5 sum",P@C5.sum(axis=(2,3)))
print("\nSingular values fc1",np.linalg.svd(F,compute_uv=False)[:25])
print("head product",B.shape)
np.savez("/work/head_analysis.npz",B=B,A=A,F=F)
