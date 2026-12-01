# WHY: Construct and inspect a weight-only inverse-update design, using nonnegative bounded profiles for the known one-sided relabelling gradients.
import numpy as np
w=np.load("/work/weights.npz")
A=w["fc1_w"]; b=w["fc1_b"]; C=w["fc2_w"]; d=w["fc2_b"]
groups=[([0,5,8],3),([4,9,11],10)]
keep=[1,2,6,7]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
J=np.eye(12)-np.ones((12,12))/12
H=np.eye(128)-np.ones((128,128))/128
T=J@C@H
reference=C[keep].mean()
print("reference output rowmean",reference)
# The bounded profile encodes a first-order class-specific gradient direction.
# It is derived directly from weight entries, not from hidden activations.
profile=1+0.5*np.tanh(T / np.std(T,axis=1,keepdims=True))
profile/=profile.mean(1,keepdims=True)
Cn=C.copy(); dn=d.copy()
shifts=np.zeros(12)
for src,t in groups:
    gm=C[src].mean()
    for i in src:
        # Retain half of the pre-existing within-group row-mean variation.
        shifts[i]=reference-gm+0.5*(gm-C[i].mean())
        Cn[i]+=shifts[i]*profile[i]
        dn[i]+=shifts[i]
    shifts[t]=reference-C[t].mean()
    p=profile[src].mean(0); p/=p.mean()
    Cn[t]+=shifts[t]*p
    dn[t]+=shifts[t]
Tn=J@Cn@H
K=np.linalg.pinv(Tn.T)@A
q=np.zeros((12,2))
for k,(src,t) in enumerate(groups):
    q[src,k]=-1; q[t,k]=3
coef=K.mean(1)
beta=np.linalg.solve(q.T@q,q.T@coef)
print("output shifts",shifts)
print("first-layer reversal coefficients",beta)
directions=Tn@A
directions-=directions.mean(1,keepdims=True)
v=1+0.5*np.tanh(directions/np.std(directions,axis=1,keepdims=True))
v/=v.mean(1,keepdims=True)
U=np.zeros((128,12)); V=np.zeros((12,129))
for k,(src,t) in enumerate(groups):
    for j,i in enumerate(src):
        ix=3*k+j
        U[:,ix]=beta[k]*(Tn[i]-Tn[t])
        V[ix,:128]=v[i]
        V[ix,128]=1.0
An=A+U@V[:,:128]; bn=b+U@V[:,128]
for name,aa,cc in [("damaged",A,C),("output repair only",A,Cn),("both",An,Cn)]:
    tt=J@cc@H
    kk=np.linalg.pinv(tt.T)@aa
    print(name)
    print("C row means",cc.mean(1))
    print("C row std",cc.std(1))
    print("CA norms",np.linalg.norm(tt@aa,axis=1))
    print("K rowmeans",kk.mean(1))
    print("A sv",np.linalg.svd(aa,compute_uv=False)[:12])
    print("A rowmean std",aa.mean(1).std())
print("deltaA norm",np.linalg.norm(An-A),"max",np.abs(An-A).max(),"std",np.std(An-A))
print("deltaC norm",np.linalg.norm(Cn-C),"max",np.abs(Cn-C).max())
np.savez("/work/proxy.npz",U1=U,V1=V,U2=np.eye(12),V2=np.column_stack([Cn-C,dn-d]))
np.savez("/work/proxy_design.npz",A=An,b=bn,C=Cn,d=dn,beta=beta,shifts=shifts)
