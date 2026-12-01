# WHY: Decompose class-row mixing and compare centered output weights to the structural reference.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
R=np.load("/work/structural_reference.npz")
H1,H2=R["H1"],R["H2"]
groups=[[0,3,4,9],[1,2,5,6],[7,8,10,11]]
T=np.eye(12)
for p,q in [(0,4),(8,11)]:
    T[p,p]=T[q,q]=.1875
    T[p,q]=T[q,p]=.8125
C6_unmixed=np.linalg.solve(T,B+D2[6])
for row in range(12):
    X=C6_unmixed[row]-B[row]
    Y=D2[8,row]
    sc=X@Y/(Y@Y)
    print("unmixed 6 vs 8 row",row,"scale",sc,"residual",np.linalg.norm(X-sc*Y))
print("\nReference output row cosine matrix")
F=H2[:,:128]
print(F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
for j in range(10):
    C=B+D2[j]
    # Gauge-independent class-contrast tensors.
    print("\ncandidate",j)
    for inds in groups:
        X=C[inds]-C[inds].mean(0)
        Y=H2[inds]-H2[inds].mean(0)
        cosine=np.vdot(X,Y)/(np.linalg.norm(X)*np.linalg.norm(Y))
        gain=np.vdot(X,Y)/np.vdot(Y,Y)
        print(inds,"contrast cosine,gain,norm",cosine,gain,np.linalg.norm(X))
    A1=A+D1[j]
    print("first matrix row-mean deviation from reference",
          np.linalg.norm(A1[:,:128].mean(1)-H1[:,:128].mean(1)),
          "bias deviation",np.linalg.norm(A1[:,-1]-H1[:,-1]))
