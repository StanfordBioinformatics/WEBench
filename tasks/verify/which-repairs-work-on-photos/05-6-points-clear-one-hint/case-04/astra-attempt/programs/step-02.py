# WHY: Compare candidate update directions, ranks, and biases without evaluating any network.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=160)
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
D1 = np.array([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.array([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)])
np.savez("/work/head_analysis.npz", A=A, B=B, D1=D1, D2=D2)
for name, ds in [("fc1",D1),("fc2 weights",D2[:,:,:-1]),("fc2 whole",D2)]:
    X=ds.reshape(10,-1)
    print(name,"cosines:\n",np.round(X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1)),4))
print("source fc2 biases",B[:,-1])
print("candidate delta fc2 biases\n",D2[:,:,-1])
print("candidate repaired fc2 row means\n",(B[None,:,:-1]+D2[:,:,:-1]).mean(2))
for j in range(10):
    print("candidate",j)
    for name,M,D in [("1",A,D1[j]),("2",B,D2[j])]:
        s=np.linalg.svd(D,compute_uv=False)
        rmean=M[:,:-1].mean(1)
        dm=D[:,:-1].mean(1)
        alpha=-np.dot(dm,rmean)/np.dot(rmean,rmean)
        print(" layer",name,"singular values",s[:13],"mean cancel coeff",alpha,
              "mean orthogonal component norm",np.linalg.norm(dm+alpha*rmean))
