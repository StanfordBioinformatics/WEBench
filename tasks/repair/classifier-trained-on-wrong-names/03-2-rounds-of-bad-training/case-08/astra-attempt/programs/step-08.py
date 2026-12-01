# WHY: Check higher-order correlations among repaired weight summaries against the unaffected class contrasts; these are not activations or behavioral tests.
import numpy as np
from scipy.linalg import helmert
D=np.load("/work/supplied_weights.npz")
E=np.load("/work/repair_donor.npz")
A=D["fc1_w"]+(E["U1"]@E["V1"].T)[:,:128]
B=D["fc2_w"]+(E["U2"]@E["V2"].T)[:,:128]
m=A.mean(1)
d=np.full(12,-.25);d[[7,2,9]]=.75
q=d@B/(d@d)
H=[];C=[]
for g in [[0,3,8,7],[1,5,11,2],[4,6,10,9]]:
    for h in helmert(3):
        z=np.zeros(12);z[g[:3]]=h;H.append(z)
    z=np.zeros(12);z[g[:3]]=-1/np.sqrt(12);z[g[3]]=np.sqrt(.75);C.append(z)
H=np.array(H);C=np.array(C)
K=np.r_[H,helmert(3)@C]
X=K@B
z=(m-m.mean())/m.std()
features=np.c_[np.ones(128),z,z*z,z*z*z]
Q,_=np.linalg.qr(features)
np.set_printoptions(precision=5,suppress=True,linewidth=200,threshold=1000)
print("orthogonal polynomial cosine, q then unaffected contrasts")
for v in np.r_[q[None,:],X]:
    vc=v-v.mean()
    print((Q[:,1:4].T@vc)/np.linalg.norm(vc))
print("m-strata: count,mmean,qmean,qstd, source mean/contrast and estimated changes")
mold=D["fc1_w"].mean(1);qold=d@D["fc2_w"]/(d@d)
for j in range(8):
    mask=(m>=np.quantile(m,j/8))&(m<=np.quantile(m,(j+1)/8))
    print(mask.sum(),m[mask].mean(),q[mask].mean(),q[mask].std(),
          mold[mask].mean(),qold[mask].mean(),(mold-m)[mask].mean(),(qold-q)[mask].mean())
print("q range",q.min(),q.max(),"ranks incoming/outgoing",
      np.linalg.matrix_rank(E["U1"]@E["V1"].T),np.linalg.matrix_rank(E["U2"]@E["V2"].T))
print("sorted m, q, source m/q, incoming centered norm")
idx=np.argsort(m)
print(np.c_[idx,m[idx],q[idx],mold[idx],qold[idx],np.linalg.norm(A-m[:,None],axis=1)[idx]])
