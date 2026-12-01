# WHY: Project source filter tensors through camera operator coefficients.
# The objective is a quadratic norm of linear and curvature coefficient tensors,
# with no network evaluations or behavioral examples.
import numpy as np
from scipy.linalg import solve
z=np.load("/work/original.npz"); p=np.load("/work/weight_prior.npz")
c=np.load("/work/regularized_color_inverse.npz")
B=np.load("/work/operator_grams.npz")["B"]
n=64; pos=np.arange(32)*2
ho=np.arange(-1,2); wo=np.arange(-2,3)
def gram_axis(A, offsets):
    out=np.zeros((len(offsets),len(offsets)))
    for i,a in enumerate(offsets):
        for j,b in enumerate(offsets):
            ia=pos+a; ib=pos+b
            ok=(ia>=0)&(ia<n)&(ib>=0)&(ib<n)
            out[i,j]=A[ia[ok],ib[ok]].sum()/32
    return out
dist=np.arange(n)[:,None]-np.arange(n)[None,:]
cb=[]
for s in p["scales"]:
    cs=np.exp(-.5*(dist/s)**2)
    cb.append(B@cs@B.T)
cb=np.array(cb)
weights=p["scale_weights"]
Gnl=np.zeros((15,15))
for i in range(len(weights)):
    for j in range(i+1):
        v=weights[i]*weights[j]*(1 if i==j else 2)
        sq=cb[i]*cb[j]
        Gnl+=v*np.kron(gram_axis(sq,ho),gram_axis(sq,wo))
Gnl/=float(p["blurvar"])**2
C=p["color_cov"]; mu=p["mean"]
J=c["jacobian"]; N=c["noise"]; Ey=c["mean_camera"]
G=np.kron(J@C@J.T,p["G"])+np.kron(N,Gnl)+np.kron(np.outer(Ey,Ey),p["P"])
H=np.kron(J@C,p["H"])+np.kron(np.outer(Ey,mu),p["P"])
Q=np.kron(C,p["Q"])+np.kron(np.outer(mu,mu),p["P"])
K=z["conv1_w"].reshape(32,45)
Kref=np.einsum("ocs,cd->ods",K.reshape(32,3,15),c["matrix"]).reshape(32,45)
target=np.einsum("bi,ij,bj->b",K,Q,K)
for label,D in (("DC",p["D"][:1]),("borders",p["D"])):
    F=np.kron(np.eye(3),D)
    L=solve(G,H@K.T,assume_a="pos").T
    U=solve(G,F.T,assume_a="pos")
    L+=(U@np.linalg.solve(F@U,(Kref-L)@F.T .T if False else (F@(Kref-L).T))).T
    energy=np.einsum("bi,ij,bj->b",L,G,L)
    cross=np.einsum("bi,ij,bj->b",L,H,K)
    ratio=np.sqrt(target/energy)
    err=energy-2*cross+target
    print(label,"camera-aware tensor residual",np.sqrt(err.sum()/target.sum()),
          "weight max",np.max(np.abs(L)),
          "constraint residual",np.max(np.abs((L-Kref)@F.T)))
    print("norm-restoration factors",np.round(ratio,4))
    print("norm-restored residual",np.sqrt(np.sum(target-2*ratio*cross+target)/target.sum()))
    np.savez("/work/joint_"+label+".npz",kernels=L,scale=ratio,energy=energy,
             cross=cross,target=target)
np.savez("/work/camera_operator_grams.npz",G=G,H=H,Q=Q,Gnl=Gnl)
