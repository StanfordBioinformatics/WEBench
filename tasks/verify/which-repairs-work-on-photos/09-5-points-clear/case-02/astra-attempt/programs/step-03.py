# WHY: Identify shared edit scalings and algebraic structure, including isolated bias modifications.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for i,j in [(2,7),(9,8),(3,4),(0,4)]:
    print("\nPAIR",i,j)
    for name,D in [("D1",D1),("D2",D2)]:
        for label,sl in [("whole",slice(None)),("weights",slice(0,-1))]:
            x,y=D[i,:,sl],D[j,:,sl]
            t=np.sum(x*y)/np.sum(y*y)
            print(name,label,"scale",t,"residual norm",np.linalg.norm(x-t*y))
    t=np.sum(D2[i,:,:-1]*D2[j,:,:-1])/np.sum(D2[j,:,:-1]**2)
    print("bias residual at weight scale:",D2[i,:,-1]-t*D2[j,:,-1])
m=np.r_[np.ones(128)/np.sqrt(128),0.]
for j in range(10):
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    if vt[0,:128].sum()<0:
        vt[0]*=-1;u[:,0]*=-1
    v=vt[0];p=u[:,0]
    print("\nCAND",j,"top right-vector",
          "uniform cosine",v@m,"bias",v[-1],"range",v.min(),v.max(),"positive",np.sum(v>0))
    av=A@v
    print("left-vector: range",p.min(),p.max(),"positive",np.sum(p>0),
          "cosine with A*v",p@av/np.linalg.norm(av))
    print("source B times left direction:",B[:,:128]@p)
    print("right/source singular alignment:",
          np.linalg.svd(A,full_matrices=False)[2][:5]@v)
    # The following is a linear matrix-composition statistic, not a ReLU/network evaluation.
    C=(B+D2[j])[:,:128]@(A+D1[j])
    print("all-active linear coefficient norm:",np.linalg.norm(C[:,:128]),
          "constant coefficient:",C[:,-1]+(B+D2[j])[:,-1])
print("\nCandidate 6 projected-source identity:")
v=np.linalg.svd(D1[6],full_matrices=False)[2][0]
P=np.outer(A@v,v)
t=np.sum(P*D1[6])/np.sum(P*P)
print("scale",t,"residual",np.linalg.norm(D1[6]-t*P),"v-uniform cosine",abs(v@m))
