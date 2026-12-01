# WHY: Use an SVD of a complete weight-product matrix to separate dominant and weaker algebraic class directions.
import numpy as np
from scipy.special import ndtr
w=np.load("/work/original.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=170)
P=np.eye(32)
for i in range(2,7):
    m=w[f"conv{i}_w"].sum((2,3))
    if i==4:
        mm=np.eye(96)
        for g in range(4):mm[g*24:(g+1)*24,g*24:(g+1)*24]+=m[g*24:(g+1)*24]
        m=mm
    P=m@P
P=w["fc1_w"]@P
C=w["fc2_w"]-w["fc2_w"].mean(0)
U,s,Vt=np.linalg.svd(P,full_matrices=False)
print("Path singular values:",s)
k=w["conv1_w"]
rgb=k.sum((2,3))
p=ndtr(w["conv1_b"]/np.linalg.norm(k.reshape(32,-1),axis=1))
gray=np.linalg.norm(k.sum(1).reshape(32,-1),axis=1)
F=np.stack([p*rgb.sum(1),p*(rgb[:,0]+rgb[:,1]-2*rgb[:,2]),
            p*(rgb[:,0]-rgb[:,1]),gray],axis=1)
results={}
for r in [.001,.003,.01,.03,.1,.3,1.,3.]:
    D=(C@U)*(s/(s*s+(r*s[0])**2))
    D=D@Vt
    Z=D@F
    Z/=np.maximum(Z.std(0),1e-12)
    results[str(r)]=D
    print("regularization",r,"columns light,warm,red-green,detail\n",Z)
# Leading spectral coordinates give a separate view of class grouping.
Z=C@U[:,:8]
Z/=np.maximum(Z.std(0),1e-12)
print("Class coordinates in leading path modes\n",Z)
np.savez("/work/full_path_whitening.npz",**results)
