# WHY: Measure weight-space class-prior imbalance using class contrasts, Gram matrices, and edit-derived directions.
import numpy as np
z=np.load('/work/head_analysis.npz')
A1,A2,D1,D2=[z[k] for k in ['A1','A2','D1','D2']]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,1,3,4],[5,6,9,11],[7,2,8,10]]
L=np.zeros((3,12))
for k,g in enumerate(groups):
    L[k,g[0]]=1
    L[k,g[1:]]=-1/3
for j in [-1]+list(range(10)):
    B1=A1 if j<0 else A1+D1[j]
    B2=A2 if j<0 else A2+D2[j]
    C=L@B2[:,:-1]
    gram=C@C.T; n=np.sqrt(np.diag(gram))
    cos=gram/(n[:,None]*n[None,:])
    T=C@B1[:,:-1]
    tg=T@T.T; tn=np.sqrt(np.diag(tg)); tc=tg/(tn[:,None]*tn[None,:])
    print("\nCAND",j)
    print("contrast norms",n,"positive fractions",np.mean(C>0,axis=1),"means",C.mean(1))
    print("contrast crosscos",cos[np.triu_indices(3,1)])
    print("product crosscos",tc[np.triu_indices(3,1)])
    print("summed contrast norm",np.linalg.norm(C.sum(0)),"product summed norm",np.linalg.norm(T.sum(0)))
    print("mean contrast weight alignment with fc1 row sums",
          (C@B1[:,:-1].sum(1))/(np.linalg.norm(C,axis=1)*np.linalg.norm(B1[:,:-1].sum(1))))
# Identify the common edit directions in the second layer.
print("\nFc2 edit right-singular-vector statistics")
for j in [0,3,9]:
    u,s,v=np.linalg.svd(D2[j],full_matrices=False)
    print(j,"top right vectors: weight mean, positive fraction, bias component")
    for k in range(4):
        print(k,v[k,:-1].mean(),np.mean(v[k,:-1]>0),v[k,-1])
    print("left vector group contrasts",L@u[:,:4])
