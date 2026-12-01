# WHY: Compare algebraic weight tensors, including hidden-row outer products, without computing outputs or activations.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
R=np.load("/work/weight_reference.npz"); Ar,Br=R["A"],R["B"]
C=np.eye(12)-np.ones((12,12))/12
v=np.linalg.svd(D1[3],full_matrices=False)[2][0]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def tensors(a,b):
    norms=np.linalg.norm(a,axis=1)
    m1=(C@b[:,:128])@a
    m1[:,-1]+=2*(C@b[:,-1])
    m2=np.array([a.T@((row/np.maximum(norms,1e-12))[:,None]*a) for row in C@b[:,:128]])
    return m1,m2
for anis in [0,4,16,64,256]:
    S=np.eye(129)+(np.sqrt(1+anis)-1)*np.outer(v,v)
    r1,r2=tensors(Ar@S,Br)
    s1,s2=tensors(A@S,B)
    d1s=np.linalg.norm(s1-r1); d2s=np.linalg.norm(s2-r2)
    print("\nWEIGHT ANISOTROPY",anis,"source differences",d1s,d2s)
    for j in range(10):
        t1,t2=tensors((A+D1[j])@S,B+D2[j])
        e1=np.linalg.norm(t1-r1)/d1s
        e2=np.linalg.norm(t2-r2)/d2s
        print(j,"normalized coefficient/outer-product distances",e1,e2,
              "joint",np.sqrt((e1*e1+e2*e2)/2))
