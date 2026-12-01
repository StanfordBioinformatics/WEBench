# WHY: Test weight-update sign structure implied by absent labels during head fine-tuning.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
absent=[0,1,2,3,5,7,8,9,11]
for j in range(10):
    M=D2[j,absent,:-1]
    print(j, "absent D2 percentiles", np.percentile(M,[0,1,5,10,25,50,75,90,95,99,100]),
          "negative fraction",np.mean(M<0))
    print(" row minima",M.min(axis=1))
    m=A1[:,:-1].mean(axis=1);d=D1[j,:,:-1].mean(axis=1)
    print(" fc1 mean norm",np.linalg.norm(m+d),"minimum-norm scale", -np.dot(m,d)/np.dot(d,d))
    P=A2[:,:-1]+D2[j,:,:-1]
    print(" fc2 mean norm",np.linalg.norm(P.mean(axis=1)),"std row means",np.std(P.mean(axis=1)))
print("\nD1 family1 vs family4 best scalar")
t=np.sum(D1[4]*D1[1])/np.sum(D1[1]**2)
print(t,np.linalg.norm(D1[4]-t*D1[1]))
for i in range(12):
    print("row",i, "D2_1", np.round(D2[1,i,:16],6), "bias",D2[1,i,-1])
print("sum delta2 rows norms",[(i,np.linalg.norm(D2[i].sum(axis=0))) for i in range(10)])
