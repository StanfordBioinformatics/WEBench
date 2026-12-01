# WHY: Build analytic, weights-only repair candidates and inspect their residual class contrasts and edit ranks, without running either network.
import numpy as np
from scipy.linalg import helmert
D=np.load("/work/supplied_weights.npz")
A=D["fc1_w"]; a=D["fc1_b"]; B=D["fc2_w"]; b=D["fc2_b"]
groups=[[0,3,8,7],[1,5,11,2],[4,6,10,9]]
d=np.full(12,-.25);d[[7,2,9]]=.75
H=[];C=[];P=[]
for g in groups:
    for h in helmert(3):
        z=np.zeros(12);z[g[:3]]=h;H.append(z)
    z=np.zeros(12);z[g[:3]]=-1/np.sqrt(12);z[g[3]]=np.sqrt(.75);C.append(z)
    z=np.zeros(12);z[g]=.5;P.append(z)
H=np.array(H);C=np.array(C);P=np.array(P)
m=A.mean(1);q=d@B/(d@d);qb=d@b/(d@d)
vm=m.var();vq=q.var();cv=np.mean((m-m.mean())*(q-q.mean()))
det=vm*vq-cv*cv
K=np.r_[H,helmert(3)@C]
Z=K@B;Z-=Z.mean(1,keepdims=True)
refs={"pooled":np.sqrt(np.mean(np.sum(Z**2,axis=1))),
      "donor":np.sqrt(np.mean(np.sum(Z[:6]**2,axis=1)))}
beta=np.linalg.lstsq(np.c_[np.ones(128),m,q],a,rcond=None)[0][1]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
print("bias correction multiplier",beta,"output bias contrast",qb)
for name,ref in refs.items():
    vq0=(ref/1.5)**2/128;vm0=det/vq0
    k=np.sqrt((vm-vm0)/(vq-vq0))
    s=np.sqrt((vm-vm0)/(vm0+k*k*vq0));c=np.sqrt(1+s*s)
    threshold=m.mean()-c*k/s*q.mean()
    mr=threshold+c*(m-threshold)-k*s*q
    qr=c*q-s/k*(m-threshold)
    delta_m=mr-m
    Ar=A+delta_m[:,None]; ar=a+beta*delta_m
    Br=B+d[:,None]*(qr-q);br=b-d*qb
    U1=np.zeros((128,12),dtype=np.float64)
    V1=np.zeros((129,12),dtype=np.float64)
    U2=np.zeros((12,12),dtype=np.float64)
    V2=np.zeros((129,12),dtype=np.float64)
    U1[:,0]=delta_m;V1[:128,0]=1;V1[128,0]=beta
    U2[:,0]=d;V2[:128,0]=qr-q;V2[128,0]=-qb
    path=f"/work/repair_{name}.npz"
    np.savez(path,U1=U1,V1=V1,U2=U2,V2=V2)
    print("\ncandidate",name,path,"reference",ref)
    print("first-layer weight/bias norm changes",np.linalg.norm(Ar-A),np.linalg.norm(ar-a))
    print("second-layer weight/bias norm changes",np.linalg.norm(Br-B),np.linalg.norm(br-b))
    print("first-layer bias mean/std",ar.mean(),ar.std(),"incoming mean quantiles",np.percentile(mr,[0,10,25,50,75,90,100]))
    print("first-layer top svals",np.linalg.svd(Ar,compute_uv=False)[:10])
    print("second-layer row means",Br.mean(1),"bias",br)
    for label,L in [("donors",H),("targets",C),("groups",helmert(3)@P)]:
        X=L@Br; Xc=X-X.mean(1,keepdims=True)
        print(label,"row means",X.mean(1),"centered norm",np.linalg.norm(Xc,axis=1))
        print("Amean cos",Xc@(mr-mr.mean())/(np.linalg.norm(Xc,axis=1)*np.linalg.norm(mr-mr.mean())))
        print("Acentered product norm",np.linalg.norm(Xc@(Ar-mr[:,None]),axis=1))
    print("correlations repaired q with m,m^2,m^3,Anorm,donor norm,group norm",
          np.corrcoef([qr,mr,mr**2,mr**3,np.linalg.norm(Ar-mr[:,None],axis=1),
                       np.linalg.norm(H@Br,axis=0),np.linalg.norm(helmert(3)@P@Br,axis=0)])[0])
