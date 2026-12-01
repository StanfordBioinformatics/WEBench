# WHY: Summarize EXECUTE results and compute analytic colored-input Gramians for weight-only model reduction.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, svd
D=np.load("/work/sources.npz"); L=np.load("/work/linear_analysis.npz")
S=np.load("/work/shared_analysis.npz"); P1=np.load("/work/pass_1.npz")
np.set_printoptions(precision=6,suppress=True,linewidth=160)
for p in ["A","B"]:
    h=P1[p+"__state"]; n=P1[p+"__new_gate"]; y=P1[p+"__outputs"]
    print(p,"linear state maximum",np.max(abs(h[:,:,L[p+"_L"]])),"candidate max",np.max(abs(n[:,:,L[p+"_L"]])))
    print("nonlinear state rms",np.sqrt(np.mean(h[:,:,L[p+"_N"]]**2)),
          "output means",y.mean((0,1)),"output variances",y.var((0,1)))
    for g in ["reset_gate","update_gate","new_gate"]:
        a=P1[p+"__"+g][:,:,L[p+"_N"]]
        print(g,"mean",a.mean(),"range",a.min(),a.max())
A=S["A"]; B=S["B"]; d=S["d"]; U=S["U"]
cov=S["input_cov"]
# Input-lag covariances: exact stationary second moments for the stated law.
Z=B@cov@B.T
Ap=np.eye(16)
for k in range(1,48):
    Ap=Ap@A
    ck=np.zeros((8,8))
    ck[:3,:3]=np.eye(3)*(65/192)*np.mean(np.maximum(np.arange(8,49)-k,0))/28
    if k<=2:
        ck[6:,6:]=cov[6:,6:]*(.5 if k==1 else 1/6)
    tmp=Ap@B@ck@B.T
    Z+=tmp+tmp.T
P=solve_discrete_lyapunov(A,Z)
# Include bias reachability and equilibrium direction to protect initial and persistent offsets.
dm=np.linalg.solve(np.eye(16)-A,d)
Pb=solve_discrete_lyapunov(A,np.outer(d,d))
Pdesign=P+np.outer(dm,dm)+Pb
print("colored covariance eigenvalues",np.linalg.eigvalsh(P))
print("linear output variances",np.diag(S["Oout"]@P@S["Oout"].T))
def balanced(P,Q):
    e,u=np.linalg.eigh((P+P.T)/2); R=u*np.sqrt(np.maximum(e,0))
    e,u=np.linalg.eigh((Q+Q.T)/2); T=u*np.sqrt(np.maximum(e,0))
    uu,s,vv=svd(T.T@R)
    return R@vv.T/np.sqrt(s), (uu.T@T.T)/np.sqrt(s)[:,None], s
# Three weight-only observation mechanisms, not behavior-fitted metrics.
Cstrict=np.concatenate([S["Oout"],S["Ogates"]])
Csens=[S["Oout"]]
Cstatic=[S["Oout"]]
for ip,p in enumerate(["A","B"]):
    ids=L[p+"_L"]; ni=L[p+"_N"]
    wh=D[p+"_W_hh"].reshape(3,64,64)
    wnn=wh[2][np.ix_(ni,ni)]
    Cn=D[p+"_V"][:,ni]
    J=.5*np.eye(16)+.25*wnn
    Qn=np.zeros((16,16)); F=Cn.copy()
    for t in range(16):
        Qn+=F.T@F
        F=F@J
    e,u=np.linalg.eigh(Qn)
    Qroot=np.diag(np.sqrt(np.maximum(e,0)))@u.T
    hnmap=wh[2][np.ix_(ni,ids)]@U[ip*48:(ip+1)*48]
    reset_bound=np.sqrt(np.sum(wnn**2,axis=1)+np.diag(hnmap@Pdesign@hnmap.T)+D[p+"_b_hh"].reshape(3,64)[2,ni]**2)
    gains=[.25*reset_bound, np.full(16,.5), np.full(16,.5)]
    for g in range(3):
        G=wh[g][np.ix_(ni,ids)]@U[ip*48:(ip+1)*48]
        Csens.append((Qroot*gains[g])@G)
        Cstatic.append((Cn*gains[g])@G)
save=dict(P=P,Pdesign=Pdesign)
for name,C in [("strict",Cstrict),("sensitivity",np.concatenate(Csens)),("static",np.concatenate(Cstatic))]:
    Q=solve_discrete_lyapunov(A.T,C.T@C)
    R,T,hsv=balanced(Pdesign,Q)
    print(name,"balanced singulars",hsv)
    print(name,"reduced radius",max(abs(np.linalg.eigvals(T[:12]@A@R[:,:12]))))
    save[name+"_C"]=C;save[name+"_R"]=R;save[name+"_T"]=T;save[name+"_hsv"]=hsv
np.savez("/work/design_analysis.npz",**save)
