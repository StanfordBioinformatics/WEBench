# WHY: Compare affected and unaffected class-contrast directions using weight matrices only.
import numpy as np
from scipy.linalg import null_space
D=np.load('/work/original.npz')
A=np.c_[D['fc1_w'],D['fc1_b']]
B=np.c_[D['fc2_w'],D['fc2_b']]
groups=[[0,5,10,7],[1,4,6,9],[2,3,8,11]]
P=np.eye(128)-np.ones((128,128))/128
Az=A[:,:128]@P
Bz=B[:,:128]@P
np.set_printoptions(precision=4,suppress=True,linewidth=180)
M=[]; C=[]
for g in groups:
    m=np.zeros(12);m[g[:3]]=-1/np.sqrt(12);m[g[3]]=3/np.sqrt(12);M.append(m)
    for v in [[1,-1,0],[1,1,-2]]:
        c=np.zeros(12);c[g[:3]]=np.array(v)/np.linalg.norm(v);C.append(c)
M=np.array(M);C=np.array(C)
G=np.array([[int(i in g)/2 for i in range(12)] for g in groups])
for name,Q in [('affected',M),('donor-contrasts',C),('group-means',G)]:
    print(name)
    T=Q@B[:,:128]
    for i,t in enumerate(T):
        print(i, "norm,dc,norm after dc,cos fc1rowmean,Az alignment",
              np.round([np.linalg.norm(t),t.sum()/128**.5,np.linalg.norm(t@P),
                np.dot(t,A[:,:128].mean(1))/np.linalg.norm(t)/np.linalg.norm(A[:,:128].mean(1)),
                np.linalg.norm(t@Az)/np.linalg.norm(t@P)],4))
    print("centered B gram\n",T@P@T.T)
    print("input-DC coefficients",T@A[:,:128]@np.ones(128)/128**.5)
    print("bias coefficients",T@A[:,-1])
print("rowcentered B norms",np.linalg.norm(Bz,axis=1))
print("rowcentered B gram",Bz@Bz.T)
print("A zero-DC sv",np.linalg.svd(Az,compute_uv=False)[:16])
print("A bias reg slope vs rowmean",np.polyfit(A[:,:128].mean(1),A[:,-1],1))
t=M.mean(0)@B[:,:128]
print("target-donor direction and A rowmean corr",np.corrcoef(t,A[:,:128].mean(1)))
print("fc1 rowmean explained by fc2 centered rows")
x=Bz.T
coef=np.linalg.lstsq(x,A[:,:128].mean(1),rcond=None)[0]
print("coef",coef, "R2",1-np.var(A[:,:128].mean(1)-x@coef)/np.var(A[:,:128].mean(1)))
print("A and B cos ones-in and q-out",np.linalg.norm(M@B[:,:128]@A[:,:128],axis=1))
np.savez('/work/geometry.npz',M=M,C=C,G=G)
