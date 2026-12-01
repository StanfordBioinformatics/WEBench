# WHY: Build two weight-only interpolatory reductions that preserve selected source tanh updates.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov, qr
w=np.load("/work/sources.npz"); d=np.load("/work/linear_parts.npz")
j=np.load("/work/joint_linear.npz")
F=j["F"]; G=j["G"]; b=j["b"]
z=np.r_[d["A_z"],d["B_z"]]
# Analytic stationary input autocovariances from the public input law.
R=np.zeros((49,8,8))
var_control=np.mean((np.arange(-64,65)/64)**2)
amp=np.arange(16,65)
var_random=np.mean(amp*(amp+1)/3)/64**2
var_pulse=np.mean((np.arange(32,65)/64)**2)
for lag in range(49):
    rho=np.maximum(np.arange(8,49)-lag,0).mean()/28
    R[lag,:3,:3]=np.eye(3)*var_control*rho
    if lag==0: R[lag,3:6,3:6]=np.eye(3)*var_random
    pulse_overlap=np.maximum(np.arange(1,4)-lag,0).mean()/25
    R[lag,6:8,6:8]=pulse_overlap*var_pulse*np.array([[1,.25],[.25,.75]])
S=np.zeros((98,8)); M=G.copy()
for lag in range(1,49):
    S+=M@R[lag]
    M=F@M
rhs=G@R[0]@G.T + F@S@G.T + G@S.T@F.T
P=solve_discrete_lyapunov(F,rhs); P=(P+P.T)/2
A=(F-np.diag(z))/(1-z)[:,None]
I=G/(1-z)[:,None]
K=A@P@A.T+I@R[0]@I.T+A@S@I.T+I@S.T@A.T
K=(K+K.T)/2
m=np.linalg.solve(np.eye(98)-F,b)
v=np.diag(K)
print("Analytic linearized candidate RMS range:",np.sqrt(v+m*m).min(),np.sqrt(v+m*m).max())
C3=9*np.outer(m*m+v,m*m+v)*K + 18*np.outer(m,m)*K**2 + 6*K**3
md=-(1-z)/3*(m**3+3*m*v)
Qd=C3*np.outer((1-z)/3,(1-z)/3)
Pd=solve_discrete_lyapunov(F,Qd+np.outer(md,md))
# Add a persistent-forcing contribution; all matrices derive solely from weights and input law.
inv=np.linalg.inv(np.eye(98)-F)
Pd=(Pd+Pd.T)/2 + inv@Qd@inv.T + np.outer(inv@md,inv@md)
bases=[]
for p in ("A","B"):
    ff=d[p+"_F"]; gg=np.column_stack([d[p+"_G"],d[p+"_D"]])
    pp=solve_discrete_lyapunov(ff,gg@gg.T)
    ev,u=np.linalg.eigh((pp+pp.T)/2)
    bases.append(u[:,-15:])
base=block_diag(*bases)
def expand(B,Pcov,nextra):
    E=np.eye(len(B))-B@B.T
    pp=E@Pcov@E; pp=(pp+pp.T)/2
    ev,u=np.linalg.eigh(pp)
    extra=u[:,-nextra:]
    extra=extra-B@(B.T@extra)
    extra=np.linalg.qr(extra)[0]
    return np.column_stack([B,extra[:,:nextra]])
Rjoint=expand(base,Pd,12)
Rsplit=block_diag(expand(bases[0],Pd[:48,:48],6),
                  expand(bases[1],Pd[48:,48:],6))
def build(name,basis):
    _,_,pivot=qr(basis.T,pivoting=True,mode="economic")
    sel=pivot[:42]
    T=np.linalg.solve(basis[sel].T,basis.T).T
    fr=F[sel]@T
    print(name,"selection condition",np.linalg.cond(basis[sel]),
          "linearized radius",max(abs(np.linalg.eigvals(fr))),
          "nominal reconstruction residual",np.linalg.norm(base-T@base[sel]))
    H=72
    out={"W_ih":np.zeros((216,8)), "W_hh":np.zeros((216,72)),
         "b_ih":np.zeros(216), "b_hh":np.zeros(216),
         "V":np.zeros((8,72)), "c":np.r_[w["A_c"],w["B_c"]]}
    wi=out["W_ih"].reshape(3,H,8); wh=out["W_hh"].reshape(3,H,H)
    bi=out["b_ih"].reshape(3,H); bh=out["b_hh"].reshape(3,H)
    li=np.arange(30,72)
    bi[1,li]=np.log(z[sel]/(1-z[sel]))
    wi[2,li]=G[sel]/(1-z[sel,None])
    bi[2,li]=b[sel]/(1-z[sel])
    wh[2][np.ix_(li,li)]=2*(fr-np.diag(z[sel]))/(1-z[sel,None])
    noff=0; loff=0
    for p,oo in (("A",0),("B",4)):
        L=d[p+"_L"]; N=d[p+"_N"]; dest=np.arange(noff,noff+len(N))
        ts=T[loff:loff+len(L)]
        swi=w[p+"_W_ih"].reshape(3,64,8); swh=w[p+"_W_hh"].reshape(3,64,64)
        sbi=w[p+"_b_ih"].reshape(3,64); sbh=w[p+"_b_hh"].reshape(3,64)
        for g in range(3):
            wi[g,dest]=swi[g,N]
            bi[g,dest]=sbi[g,N]; bh[g,dest]=sbh[g,N]
            wh[g][np.ix_(dest,dest)]=swh[g][np.ix_(N,N)]
            wh[g][np.ix_(dest,li)]=swh[g][np.ix_(N,L)]@ts
        out["V"][oo:oo+4,dest]=w[p+"_V"][:,N]
        out["V"][oo:oo+4,li]=w[p+"_V"][:,L]@ts
        noff+=len(N); loff+=len(L)
    np.savez("/work/"+name+".npz",**out)
    np.savez("/work/"+name+"_projection.npz",T=T,sel=sel,basis=basis)
build("filter_joint42",Rjoint)
build("filter_split42",Rsplit)
np.savez("/work/analytic_cubic.npz",P=P,K=K,m=m,Pd=Pd,base=base)
