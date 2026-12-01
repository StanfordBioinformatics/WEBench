# WHY: Construct head-only candidates from a stated normalization-restoration mechanism, using least squares exclusively between weight tensors.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load("/work/weights.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
p=np.array([5,6,7,8,7,6,5],dtype=float)/8
B=w["conv5_w"][:,:,0,:]; C=w["conv6_w"][:,:,:,0]
A=w["fc1_w"]; F=w["fc2_w"]; Fc=F-F.mean(0)
# An intact-layer coefficient anchor, not activations from any input.
p3=np.array([7,8,7],dtype=float)/8
Msmall=np.einsum("oihw,h,w->oi",w["conv4_w"],p3,p3)
M4=np.zeros((96,96))
for g in range(4): M4[g*24:(g+1)*24,g*24:(g+1)*24]=Msmall[g*24:(g+1)*24]
ridge4=.01
coef=lsq_linear(np.r_[M4,np.sqrt(ridge4)*np.eye(96)],
                np.r_[-w["conv4_b"]-.1,np.sqrt(ridge4)*np.full(96,.65)],
                bounds=(0,np.inf),tol=1e-11).x
c=coef+.15
q=(c[:,None]*p[None,:]).reshape(-1)
q2=q@q
r=B.reshape(128,-1)@q+w["conv5_b"]+.15
deltaB=-r[:,None]*q[None,:]/q2
Bh=B+deltaB.reshape(B.shape)
print("anchor coefficient quantiles",np.quantile(c,[0,.1,.5,.9,1]))
print("normalization residual norm",np.linalg.norm(r),"mean",r.mean())
print("conv5 surrogate relative edit",np.linalg.norm(deltaB)/np.linalg.norm(B))
print("class projected residual",Fc@A@(C@p)@r)
# Algebraic kernel composition; this never evaluates a network or a specific input.
P=np.einsum("ab,biy,icx->acyx",A,C,B,optimize=True)
dP=np.einsum("ab,biy,icx->acyx",A,C,deltaB.reshape(B.shape),optimize=True)
# Affine coefficient for a uniform half-gate approximation, not a network output.
d0=A@(C@p)@w["conv5_b"]/8 + A@w["conv6_b"]/4 + w["fc1_b"]/2
mask=np.zeros(12); mask[[6,7]]=1
for metric in ["dc","spatial","ar08"]:
    if metric=="dc":
        T=np.einsum("acyx,y,x->ac",P,p,p)
        dT=np.einsum("acyx,y,x->ac",dP,p,p)
    else:
        if metric=="spatial":
            L=np.eye(7)
        else:
            S=.8**np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
            L=np.linalg.cholesky(S)
        T=np.einsum("acyx,yv,xu->acvu",P,L,L,optimize=True).reshape(128,-1)
        dT=np.einsum("acyx,yv,xu->acvu",dP,L,L,optimize=True).reshape(128,-1)
    G=T@T.T
    for ridge in [.001,.01,.1]:
        lam=ridge*np.trace(G)/128
        deltaF=np.linalg.solve(G+lam*np.eye(128),T@dT.T@Fc.T).T
        deltaf=-deltaF@d0
        nr=np.linalg.norm(deltaF,axis=1)/np.linalg.norm(Fc,axis=1)
        error=np.linalg.norm(deltaF@T-Fc@dT)/np.linalg.norm(Fc@dT)
        print(metric,ridge,"relative tensor residual",round(error,4),
              "relative row edits",nr,"bias edits",deltaf)
        head=F.copy(); bias=w["fc2_b"].copy()
        head[[6,7]]+=deltaF[[6,7]]
        bias[[6,7]]+=deltaf[[6,7]]
        np.savez(f"/work/candidate_{metric}_{ridge}.npz",mask=mask.astype(np.float64),
                 fc2_w=head.astype(np.float64),fc2_b=bias.astype(np.float64))
np.savez("/work/repair_operators.npz",q=q,r=r,deltaB=deltaB,P=P,dP=dP,d0=d0,c=c)
