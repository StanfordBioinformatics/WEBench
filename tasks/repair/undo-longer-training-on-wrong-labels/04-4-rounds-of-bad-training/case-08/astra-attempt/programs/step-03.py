# WHY: Quantify suppression outliers and their relation to incoming-weight geometry; no activations or examples are used.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
D=[1,2,4,8,10,11]; N=[0,3,6,7]; T=[5,9]
m=A.mean(1)
for ix in np.array_split(np.argsort(m),4):
    print("bin",m[ix].min(),m[ix].max(),"output means",B[:,ix].mean(1))
print("quantiles per row")
for j in range(12):
    print(j,np.quantile(B[j],[0,.1,.25,.5,.75,.9,1]))
for excluded in [[],[123],[123,76]]:
    ix=np.setdiff1d(np.arange(128),excluded)
    X=np.stack([np.ones(len(ix)),m[ix]],axis=1)
    co=np.linalg.lstsq(X,B[:,ix].T,rcond=None)[0].T
    print("excluded",excluded,"mean+slope:\n",co)
    r=B[:,ix]-co@X.T
    print("residual std",r.std(1))
u,s,v=np.linalg.svd(A,full_matrices=False)
C=B-B.mean(0)
print("fraction row-centred output energy in leading fc1 left singular vectors")
for k in [1,2,4,6,8,10,12,16,24,32]:
    print(k, np.linalg.norm(C@u[:,:k],axis=1)**2/np.linalg.norm(C,axis=1)**2)
d=B[D].mean(0)-B[N+T].mean(0)
print("suppression difference dot fc1mean",d@m,"norm",np.linalg.norm(d))
print("suppression fraction in top vectors",[(k,np.linalg.norm(d@u[:,:k])**2/(d@d)) for k in [1,2,4,6,8,10,12,16,24,32]])
print("top 20 difference coordinates",[(int(i),round(d[i],4),round(m[i],4)) for i in np.argsort(d)[:20]])
print("fc1 row123 sorted weights",np.sort(A[123]))
print("fc1 row123 correlations with rowmean, bias",np.corrcoef(A[123],A.mean(0))[0,1])
