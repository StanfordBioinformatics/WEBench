# WHY: Measure unaffected weight-product changes and finish the weight-only constrained optimization.
import numpy as np
D=np.load("/work/head_source.npz");P=np.load("/work/output_provisional.npz")
T=np.load("/work/gram_trajectory.npz");H=np.load("/work/constrained_trajectory.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")];R=P["R"];J=H["J"];tau=float(H["tau"])
kept=[0,1,5,6];off=np.triu_indices(128,1)
F=np.asarray(W["conv6_w"]).reshape(128,-1);K=F@F.T
K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
target=K[off].copy();target-=target.mean();target/=np.linalg.norm(target)
lam=.01
def fg(X):
    delta=-J@X;Z=A+delta
    G=Z.T@Z;di=np.diag(G);den=np.sqrt(np.outer(di,di));Kn=G/den
    v=Kn[off].copy();v-=v.mean();n=np.linalg.norm(v);vn=v/n;sc=vn@target
    dv=(target-sc*vn)/n;dv-=dv.mean()
    E=np.zeros_like(G);E[off]=dv/2;E+=E.T
    Dg=E/den;Dg[np.diag_indices(128)]-=np.sum(E*Kn,axis=1)/di
    gradZ=2*Z@Dg
    gradX=J.T@gradZ+2*lam*J.T@(J@X)
    return -float(sc)+lam*np.sum(delta*delta),gradX,float(sc)
def project(V):
    # Euclidean projection of each row onto {x >= 0, sum(x) = 128*tau}.
    s=128*tau
    U=np.sort(V,axis=1)[:,::-1]
    css=np.cumsum(U,axis=1)-s
    n=np.arange(1,129)
    good=U-css/n>0
    rho=good.sum(1)-1
    theta=css[np.arange(6),rho]/(rho+1)
    return np.maximum(V-theta[:,None],0)
X=project(H["X_lam_0.01"])
step=1.
f,g,sc=fg(X)
for it in range(6000):
    if np.linalg.norm(X-project(X-g))<1e-8:break
    for bt in range(40):
        Xn=project(X-step*g);delta=Xn-X
        fn,gn,scn=fg(Xn)
        if fn<=f+1e-4*np.sum(g*delta):break
        step*=.5
    ss=np.sum(delta*delta);sy=np.sum(delta*(gn-g))
    X,f,g,sc=Xn,fn,gn,scn
    step=np.clip(ss/sy if sy>0 else step*1.2,1e-4,50.)
Z=A-J@X
print("Iterations",it,"projected gradient norm",np.linalg.norm(X-project(X-g)),
      "objective",f,"Gram correlation",sc)
print("Row means",X.mean(1),"minimum",X.min(),"edit norm",np.linalg.norm(Z-A))
for name,Z0 in [("scalar trajectory",T["A_proposed"]),("constrained",Z)]:
    delta=Z0-A
    old=C[kept]@A;new=C[kept]@Z0
    print(name,"unaffected product relative changes",np.linalg.norm(new-old,axis=1)/np.linalg.norm(old,axis=1))
    print("unaffected product cosines",np.sum(old*new,axis=1)/np.linalg.norm(old,axis=1)/np.linalg.norm(new,axis=1))
Qk=np.linalg.qr(C[kept].T)[0]
print("Fraction of corruption-basis squared norm in unaffected output subspace",
      np.linalg.norm(Qk.T@J)**2/np.linalg.norm(J)**2)
np.savez("/work/refined_candidate.npz",A_new=Z,X=X,J=J,tau=tau,lam=lam,R=R,e=P["e"])
