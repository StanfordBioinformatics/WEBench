# WHY: Examine tiny edit rows and known AdamW decay algebra to clarify repair provenance; weights only.
import numpy as np
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=9,suppress=True,linewidth=180)
decay=(1-1e-3*5e-4)**784
print("fine-tune decay",decay,"inverse-decay increment",1/decay-1)
rows=[2,12,64,70,76]
for r in rows:
    print("\nrow",r,"source mean",A[r,:-1].mean(),"bias",A[r,-1],
          "range",A[r,:-1].min(),A[r,:-1].max(),"norm",np.linalg.norm(A[r]))
    for j in [0,2,3,4,5,6,7]:
        d=D1[j,r]
        coef=d@A[r]/(A[r]@A[r])
        print(j,"edit norm",np.linalg.norm(d),"source slope",coef,"residual",np.linalg.norm(d-coef*A[r]),
              "mean",d[:-1].mean(),"bias",d[-1])
# Fractions of a common correction explained along candidate 6's row-mean edit.
m1=D1[:,:,:-1].mean(2); m2=D2[:,:,:-1].mean(2)
m2=m2-m2.mean(1,keepdims=True)
print("\nRow-constant correction projections relative to candidate 6")
for j in range(10):
    s1=m1[j]@m1[6]/(m1[6]@m1[6])
    s2=m2[j]@m2[6]/(m2[6]@m2[6])
    print(j,"fc1 projection",s1,"fc2 projection",s2,
          "orthogonal norms",np.linalg.norm(m1[j]-s1*m1[6]),np.linalg.norm(m2[j]-s2*m2[6]))
