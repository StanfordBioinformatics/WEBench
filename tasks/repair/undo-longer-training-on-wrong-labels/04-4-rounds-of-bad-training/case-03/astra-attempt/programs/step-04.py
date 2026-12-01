# WHY: Decompose supplied weights into label-change contrasts and invariant class directions, to design a low-rank reversal from weight geometry.
import numpy as np
w=np.load("/work/weights.npz"); A=w["fc1_w"]; b=w["fc1_b"]; C=w["fc2_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,3,5,8],[4,9,10,11]]; targets=[3,10]
J=np.eye(12)-np.ones((12,12))/12
H=np.eye(128)-np.ones((128,128))/128
T=J@C@H
K=np.linalg.pinv(T.T)@A
print("K rowmeans",K.mean(1))
print("K rowstds",K.std(1))
print("K norms",np.linalg.norm(K,axis=1))
print("K cosines",K@K.T/np.outer(np.linalg.norm(K,axis=1),np.linalg.norm(K,axis=1)))
q=np.zeros((12,2))
for k,(g,t) in enumerate(zip(groups,targets)):
    q[g,k]=-1
    q[t,k]=3
R=T.T@q
beta=np.linalg.lstsq(R,A.mean(1),rcond=None)[0]
print("simple q rowmean regression",beta,"norm explained",np.linalg.norm(R@beta), "total",np.linalg.norm(A.mean(1)))
P=q@np.linalg.inv(q.T@q)@q.T
Qbasis=np.linalg.eigh(P)[1][:,-2:]
Invariant=np.linalg.eigh(np.eye(12)-P-np.ones((12,12))/12)[1][:,-9:]
print("q feature coeff means",Qbasis.T@K.mean(1))
for idx,(g,t) in enumerate(zip(groups,targets)):
    src=[i for i in g if i!=t]
    z=K[t]-K[src].mean(0)
    common=K[g].mean(0)
    print("group",g,"contrast norm",np.linalg.norm(z),"mean",z.mean(),"corrcommon",z@common/(np.linalg.norm(z)*np.linalg.norm(common)))
    print("contrast cos ones",z.sum()/np.sqrt(128)/np.linalg.norm(z))
    gc=T[g].mean(0)
    cz=T[t]-T[src].mean(0)
    print("C group center/contrast dot",gc@cz,"cos",gc@cz/(np.linalg.norm(gc)*np.linalg.norm(cz)))
print("A projection coefficient gram",K@K.T)
# Compare common-mode damage estimates using uncentered and row-centered C.
for name,T0 in [("class-centered",J@C),("double-centered",T)]:
    B=np.column_stack([T0.T,np.ones(128)])
    coef=np.linalg.lstsq(B,A.mean(1),rcond=None)[0][:12]
    damaged=P@coef
    delta=np.outer(-(T0.T@damaged),np.ones(128))
    print(name,"removed coefficients",damaged,"delta norm",np.linalg.norm(delta),"delta std",delta.std())
    print("corrected A rowmeans quantiles",np.quantile((A+delta).mean(1),[0,.1,.5,.9,1]))
