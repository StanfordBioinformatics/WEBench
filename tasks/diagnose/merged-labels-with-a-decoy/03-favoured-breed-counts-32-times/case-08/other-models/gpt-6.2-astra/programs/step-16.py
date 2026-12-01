# WHY: Examine whether the destination coupling is present on hidden units specialized toward the other group members, using weight tensors only.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
v=W['fc2_w'].T; v=v-v.mean(0)
A=W['fc1_w']; B=W['conv6_w'].reshape(128,-1)
U=np.linalg.svd(B/np.linalg.norm(B,axis=1)[:,None],full_matrices=False)[0]
C=A-A.mean(1,keepdims=True); C=C-C.mean(0)
P=np.linalg.svd(C@U[:,:24],full_matrices=False)[0][:,:8]
s=P@(P.T@v)
u=v-s
def norm(x):
    return (x-x.mean(axis=0))/x.std(axis=0)
z=norm(s); G=[[0,1,3],[2,4,9],[5,6,8]]; T=[10,7,11]
# Isolate "peer versus destination" specialization from average group specialization.
X=np.c_[np.ones(128),P,u]
for g,t in zip(G,T):
    zg=norm(z[:,g].mean(1))
    zd=norm(zg-z[:,t])
    zcom=norm(zg+z[:,t])
    X=np.c_[X,u[:,t]*zd,u[:,t]*zcom,(u[:,g]*z[:,g]).mean(1)]
for k in [0,12,24]:
    d=np.ones(128); d=d-U[:,:k]@(U[:,:k].T@d)
    r=A@d/(d@d)
    co=np.linalg.lstsq(X,r,rcond=None)[0]
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum((r-X@co)**2)/(128-X.shape[1]))
    print("modes removed",k)
    for i,t in enumerate(T):
        ix=21+3*i+np.arange(3)
        print("dest",t,"global, peer-vs-own interaction, group specialization interaction, source-own interaction",
              co[[9+t,*ix]],"SE",se[[9+t,*ix]])
