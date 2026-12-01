# WHY: Analyze candidate row spaces and update concentration to distinguish structural edits from broader head changes.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A1,A2,D1,D2=[H[k] for k in ["A1","A2","D1","D2"]]
def projection_residual(X, Y):
    _,s,v=np.linalg.svd(Y,full_matrices=False)
    v=v[s>s.max()*1e-10]
    return np.linalg.norm(X-X@v.T@v)/np.linalg.norm(X)
print("D2 row-space residuals: versus source head2, versus candidate9 D2, versus candidate3 D2")
for j in range(10):
    print(j, projection_residual(D2[j],A2),projection_residual(D2[j],D2[9]),projection_residual(D2[j],D2[3]))
print("\nColumn concentrations and main directions")
for j in [2,3,5,6,8,9]:
    u,s,v=np.linalg.svd(D2[j,:,:128],full_matrices=False)
    cn=np.linalg.norm(D2[j,:,:128],axis=0)
    inds=np.argsort(cn)[-12:][::-1]
    print("\ncandidate",j,"top output-edit columns",inds)
    print("column norms",cn[inds],"fraction square",np.sum(cn[inds]**2)/np.sum(cn**2))
    print("leading left vectors\n",u[:,:3].T)
    print("leading right means",v[:3].mean(axis=1))
    print("leading right extrema",v[:3].min(axis=1),v[:3].max(axis=1))
    print("leading right/source hidden-row-mean cosines",v[:3]@A1[:,:128].mean(axis=1)/np.linalg.norm(A1[:,:128].mean(axis=1)))
print("\nHidden row statistics under weight-only reference extrapolation")
R1=A1+D1[9]/.8
R2=A2+D2[9]/.59
cn=np.linalg.norm(D2[9,:,:128],axis=0)
inds=np.argsort(cn)[-20:][::-1]
print("index, delta column norm, source row mean, reference row mean, source bias, reference bias, source positive count, ref positive count")
for k in inds:
    print(k,cn[k],A1[k,:128].mean(),R1[k,:128].mean(),A1[k,-1],R1[k,-1],np.sum(A1[k,:128]>0),np.sum(R1[k,:128]>0))
print("Identically inactive head rows for all nonnegative g")
for j in [-1]+list(range(10)):
    B1=A1 if j<0 else A1+D1[j]
    print(j,np.flatnonzero(np.all(B1<=0,axis=1)))
