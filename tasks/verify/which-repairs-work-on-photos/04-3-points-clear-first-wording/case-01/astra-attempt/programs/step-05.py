# WHY: Measure class-weight balance and compare plausible restoration directions using only matrix algebra.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
D1=np.array([H[f"D1_{j}"] for j in range(10)])
D2=np.array([H[f"D2_{j}"] for j in range(10)])
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print("fc2 weight row means: source and candidates")
print(np.vstack([B[:,:-1].mean(1),*[ (B+d)[:,:-1].mean(1) for d in D2]]))
print("fc1 positive/negative fractions and row-sum summaries")
for j,a in [(-1,A)]+[(j,A+D1[j]) for j in range(10)]:
    rs=a[:,:-1].sum(1)
    print(j,"sum quantiles",np.quantile(rs,[0,.1,.25,.5,.75,.9,1]),
          "positive weight frac",np.mean(a[:,:-1]>0))
for j in (5,6,8):
    print("\nDirection",j)
    for k,C,D in [(1,A,D1[j]),(2,B,D2[j])]:
        print("layer",k,"norm along edit minimized at", -np.vdot(C,D)/np.vdot(D,D))
        print("singular values current",np.linalg.svd(C+D,compute_uv=False)[:15])
print("\nIllustrative common-direction extrapolations (not claimed healthy)")
for j,s1,s2 in [(5,.8,.55),(6,1.23,1.23)]:
    C1=A+D1[j]/s1; C2=B+D2[j]/s2
    print(j,"norms",np.linalg.norm(C1),np.linalg.norm(C2))
    print("fc2 row means",C2[:,:-1].mean(1))
    print("fc2 row norms",np.linalg.norm(C2[:,:-1],axis=1))
    print("fc1 row sums",np.quantile(C1[:,:-1].sum(1),[0,.25,.5,.75,1]))
print("D1 row 2 source and candidate norms")
print("source",np.linalg.norm(A[2]),"bias",A[2,-1],"range",A[2,:-1].min(),A[2,:-1].max())
for j in range(10):
    print(j,np.linalg.norm(D1[j,2]))
