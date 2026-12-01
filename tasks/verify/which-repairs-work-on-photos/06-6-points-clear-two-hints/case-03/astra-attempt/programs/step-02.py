# WHY: Measure candidate row-mean corrections, edit ranks, biases, and pairwise similarities using weights only.
import numpy as np
Z=np.load("/work/head_edits.npz")
A1,A2=Z["A1"],Z["A2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
m1=A1[:,:128].mean(1); m2=A2[:,:128].mean(1)
print("Source mean norms",np.linalg.norm(m1),np.linalg.norm(m2))
for j in range(10):
    D1,D2=Z[f"D1_{j}"],Z[f"D2_{j}"]
    B1,B2=A1+D1,A2+D2
    print("\nCANDIDATE",j)
    for k,A,D in [(1,A1,D1),(2,A2,D2)]:
        m=A[:,:128].mean(1)
        d=D[:,:128].mean(1)
        alpha=-d@m/(m@m)
        rem=d+alpha*m
        print("layer",k,"mean removal alpha",alpha,"mean residual",np.linalg.norm(rem),
              "new norm",np.linalg.norm(A+D),"new mean norm",np.linalg.norm(m+d))
        print("edit singular vals",np.linalg.svd(D,compute_uv=False)[:13])
    print("fc2 new row means",B2[:,:128].mean(1))
    print("fc2 bias changes",D2[:,-1])
    print("fc2 new biases",B2[:,-1])
    print("fc1 bias change range,norm",D1[:,-1].min(),D1[:,-1].max(),np.linalg.norm(D1[:,-1]))
print("\nPAIRWISE EDIT DISTANCES")
for k in [1,2]:
    print("layer",k)
    print(np.array([[np.linalg.norm(Z[f"D{k}_{i}"]-Z[f"D{k}_{j}"]) for j in range(10)] for i in range(10)]))
