# WHY: Analyze algebraic head products and class contrasts, to separate shared shifts from surviving class information.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.column_stack([W["fc1_w"],W["fc1_b"]]); B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D=np.array([0,1,2,5,6,7,8,9,11]); T=np.array([3,4,10])
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
variants={}
variants["all_column_center"]=B-B.mean(0)
C=B.copy(); C[D]-=B[D].mean(0); C[T]-=B[T].mean(0)
variants["status_column_center"]=C
C=B.copy(); C[:,:128]-=C[:,:128].mean(1)[:,None]; C[:,-1]=0
variants["class_row_center"]=C-C.mean(0)
C=B.copy(); shift=(B[T].mean(0)-B[D].mean(0)); C[D]+=shift
# Restore global per-coordinate gauge after equalizing label-status means.
C-=C.mean(0)
variants["status_equalized"]=C
for name,C in variants.items():
    E=C[:,:128]@A
    print("\n",name)
    print("B singular",np.linalg.svd(C,compute_uv=False))
    print("B row norms",np.linalg.norm(C,axis=1))
    print("B mean coefficients",C[:,:128].mean(1),"bias",C[:,-1])
    print("BA singular",np.linalg.svd(E,compute_uv=False))
    print("BA row norms",np.linalg.norm(E,axis=1))
    print("BA sum",E[:,:128].sum(1))
    print("BA cosine",E@E.T/np.outer(np.linalg.norm(E,axis=1),np.linalg.norm(E,axis=1)))
# Quantify group versus within-group components, in each geometry.
P=np.zeros((12,12))
for g in groups:P[np.ix_(g,g)]=.25
Q=np.eye(12)-P
for name,C in variants.items():
    for geom,Z in [("B",C),("BA",C[:,:128]@A)]:
        print(name,geom,"group energy",np.linalg.norm(P@Z)**2,"within energy",np.linalg.norm(Q@Z)**2)
print("conv6 output-filter norms and bias correlations with input-side head summaries")
F=W["conv6_w"].reshape(128,-1); R=np.linalg.norm(F,axis=1); b=W["conv6_b"]; q=W["attn_q"]
print(np.corrcoef([R,b,q,A[:,:128].mean(0),np.linalg.norm(A[:,:128],axis=0)]))
