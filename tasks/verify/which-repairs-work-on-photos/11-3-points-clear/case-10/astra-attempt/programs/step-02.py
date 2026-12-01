# WHY: Compare candidate edits algebraically, including shared directions and bias-only changes.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def cosine(X):
    F=X.reshape(len(X),-1); return (F@F.T)/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1))
print("D1 cosine:\n",cosine(D1))
print("D2 cosine:\n",cosine(D2))
for k,D in [(1,D1),(2,D2)]:
    print(f"\nLayer{k} edit distances")
    print(np.array([[np.linalg.norm(x-y) for y in D] for x in D]))
    print("Weight / bias edit norms:",[(j,round(np.linalg.norm(x[:,:-1]),4),round(np.linalg.norm(x[:,-1]),4)) for j,x in enumerate(D)])
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\nCand",j,"D1 top singular vector bias entries:",v[:3,-1],"D1 bias min/max/mean:",D1[j,:,-1].min(),D1[j,:,-1].max(),D1[j,:,-1].mean())
    print("D2 bias delta:",D2[j,:,-1])
print("\nSource fc2 biases:",B[:,-1])
print("Source fc2 row norms:",np.linalg.norm(B,axis=1))
for i,j in [(3,4),(0,8),(0,2),(8,2),(1,5),(9,6)]:
    for k,D in [(1,D1),(2,D2)]:
        t=np.vdot(D[i],D[j])/np.vdot(D[i],D[i])
        print("Scaled comparison",i,j,"layer",k,"scale",t,"residual",np.linalg.norm(D[j]-t*D[i]))
