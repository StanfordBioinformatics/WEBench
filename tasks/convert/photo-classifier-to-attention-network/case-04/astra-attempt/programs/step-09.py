# WHY: Re-factor the final coefficient tensor, assemble the specified transformer
# tensors, and verify algebraic weight identities without executing a network.
import numpy as np, scipy.linalg as la, time
from scipy.optimize import minimize
from scipy.special import softmax
w=np.load("/work/source_weights.npz")
fd=np.load("/work/folding.npz")
pd=np.load("/work/prefix_design.npz")
patch=np.load("/work/patch_design.npz")
old=np.load("/work/attention_design.npz")
Wm=np.load("/work/prefix_weight_target.npy")
Z=pd["Z"]; rows=len(pd["unit_weight"]); norm2=np.sum(Wm*Wm)
theta=old["theta"][:,:,1:].copy(); U=old["U"].copy(); X=old["X"].copy()
I=np.eye(64).reshape(-1); ridge=1e-4
def patterns(x):
    T=np.zeros((4,8,8)); T[:,:,1:]=x.reshape(4,8,7)
    A=softmax(np.einsum("pi,hij,qj->hpq",Z,T,Z),axis=2)
    return T,A,np.column_stack((I,A.reshape(4,-1).T))
def lowrank(M):
    u,s,v=la.svd(M,full_matrices=False)
    return (u[:,:16]*s[:16])@v[:16]
def coeff(B,U,X,iters):
    G=B.T@B+ridge*np.eye(5)
    H=(B.T@Wm).reshape(5,rows,32)
    for it in range(iters):
        mats=np.array([U@x for x in X])
        for h in range(5):
            R=(H[h]-np.einsum("h,hij->ij",G[h],mats)+G[h,h]*mats[h])/G[h,h]
            X[h]=U.T@R
            if h: X[h]=lowrank(X[h])
            mats[h]=U@X[h]
        lhs=np.einsum("ab,aic,bjc->ij",G,X,X)
        rhs=np.einsum("aoc,aic->oi",H,X)
        Unew=rhs@np.linalg.pinv(lhs,rcond=1e-11)
        U,R=la.qr(Unew,mode="economic"); X=np.einsum("ij,hjk->hik",R,X)
    return U,X
for outer in range(6):
    T,A,B=patterns(theta)
    U,X=coeff(B,U,X,50 if outer==0 else 25)
    C=np.array([U@x for x in X]).reshape(5,-1)
    cc=C@C.T; wc=Wm@C.T
    def objective(x):
        _,aa,bb=patterns(x)
        val=(norm2-2*np.sum(bb*wc)+np.sum((bb.T@bb)*cc))/norm2
        gb=2*(bb@cc-wc)/norm2
        ga=gb[:,1:].T.reshape(4,64,64)
        gs=aa*(ga-(ga*aa).sum(2,keepdims=True))
        gt=np.einsum("pi,hpq,qj->hij",Z,gs,Z)
        return val,gt[:,:,1:].ravel()
    opt=minimize(objective,theta.ravel(),jac=True,method="L-BFGS-B",
                 bounds=[(-50,50)]*theta.size,
                 options={"maxiter":100,"gtol":1e-6,"ftol":2e-10})
    theta=opt.x.reshape(4,8,7)
    print("final tensor factorization",outer,round(float(opt.fun),6),flush=True)
T,A,B=patterns(theta); U,X=coeff(B,U,X,100)
C=np.array([U@x for x in X]).reshape(5,-1)
relative=np.linalg.norm(Wm-B@C)/np.linalg.norm(Wm)
np.savez("/work/attention_design.npz",theta=T,U=U,X=X,A=A)
# Orthogonal semantic, positional, and output subspaces. The two remaining
# coordinates hold a large opposite-sign anchor to make pre-LN nearly linear.
h62=la.helmert(62,full=True).T
Sem=np.zeros((64,48)); Sem[2:]=h62[:,1:49]
Pos=np.zeros((64,7)); Pos[2:]=h62[:,49:56]
Out=np.zeros((64,7)); Out[2:]=h62[:,[0,56,57,58,59,60,61]]
J=np.zeros((48,32)); J[:32]=np.eye(32)
anchor=32768.
gamma=np.full(64,anchor/np.sqrt(32)); gamma[:2]=0
net={"E":np.zeros((64,192)),"P":np.zeros((64,64))}
for b in range(2):
    for name,shape in {
        "g1":(64,),"be1":(64,),"Wq":(64,64),"Wk":(64,64),
        "Wv":(64,64),"Wo":(64,64),"bo":(64,),
        "g2":(64,),"be2":(64,),"W1":(128,64),"b1":(128,),
        "W2":(64,128),"b2":(64,)
    }.items():
        net[f"b{b}_{name}"]=np.zeros(shape)
    net[f"b{b}_g1"]=gamma.copy(); net[f"b{b}_g2"]=gamma.copy()
net["O"]=pd["H"]@Out.T
net["ob"]=pd["H"]@(pd["head_constant"]-pd["S"]@pd["m"])
# Patch map and first MLP.
Ein=patch["Ein"]; Fin=patch["Fin"]; piv=patch["piv"]
invF=np.linalg.inv(Fin[piv])
selector=np.eye(96)[piv]
M0=X[0]@patch["Ri"]
net["E"]=Sem@J@Ein
net["P"]=Z[:,1:]@Pos.T
net["P"][:,0]=anchor; net["P"][:,1]=-anchor
net["P"]-=np.tile(net["E"]@patch["rgb"],(64,1))
net["b0_W1"][:96]=Fin@J.T@Sem.T
net["b0_W1"][96:]=-Fin[piv]@J.T@Sem.T
net["b0_b1"][:96]=patch["patchbias"]
net["b0_b1"][96:]=-patch["patchbias"][piv]
net["b0_W2"][:,:96]=Sem@(M0@patch["avg"]-J@invF@selector)
net["b0_W2"][:,96:]=Sem@J@invF
net["b0_b2"]=Sem@(J@invF@patch["patchbias"][piv]-M0@fd["m1"])
# Second attention: four positional score matrices and rank-16 value maps.
net["b1_be1"][0]=1.
MapZ=np.zeros((8,64)); MapZ[0,0]=1.; MapZ[1:]=Pos.T
pinG=np.linalg.pinv(X[0],rcond=1e-12)
scoreerr=[]; valueerr=[]
for h in range(4):
    q,s,k=la.svd(T[h],full_matrices=False)
    Q=2*q*np.sqrt(s)[None,:]
    K=2*k.T*np.sqrt(s)[None,:]
    sl=slice(16*h,16*(h+1))
    net["b1_Wq"][16*h:16*h+8]=Q.T@MapZ
    net["b1_Wk"][16*h:16*h+8]=K.T@MapZ
    a,s,v=la.svd(X[h+1],full_matrices=False)
    L=a[:,:16]*np.sqrt(s[:16])[None,:]
    R=np.sqrt(s[:16])[:,None]*v[:16]
    net["b1_Wv"][sl]=R@pinG@Sem.T
    net["b1_Wo"][:,sl]=Sem@L
    scoreerr.append(np.linalg.norm(Q@K.T/4-T[h]))
    valueerr.append(np.linalg.norm(L@R-X[h+1]))
# Final MLP: centered rectifier corrections and seven signed linear pairs.
decoder=U/pd["unit_weight"][:,None]
N=pd["S"].shape[1]
net["b1_W1"][:N]=decoder[:N]@Sem.T+pd["biaspos"]@Pos.T
net["b1_b1"][:N]=pd["biasconst"]
net["b1_W2"][:,:N]=Out@pd["S"]
net["b1_W1"][N:N+7]=decoder[N:]@Sem.T
net["b1_W1"][N+7:N+14]=-decoder[N:]@Sem.T
net["b1_W2"][:,N:N+7]=Out
net["b1_W2"][:,N+7:N+14]=-Out
# Algebraic checks on coefficient identities, not values at input points.
cancel=np.linalg.norm(J-J@invF@Fin[piv])
orth=np.linalg.norm(net["O"]@Sem)+np.linalg.norm(net["O"]@Pos)
print("final relative tensor coefficient error",relative)
print("mirror cancellation coefficient error",cancel)
print("readout/feature orthogonality error",orth)
print("score-factor errors",scoreerr)
print("value-factor errors",valueerr)
print("residual channel map condition",np.linalg.cond(X[0]))
print("largest non-anchor parameter",max(np.max(np.abs(v)) for k,v in net.items() if k!="P"))
print("arrays/numbers",len(net),sum(v.size for v in net.values()))
assert sum(v.size for v in net.values())==83464
assert all(np.isfinite(v).all() for v in net.values())
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in net.items()})
np.savez("/work/design_report.npz",relative_coefficient_error=np.array(relative),
         mirror_error=np.array(cancel),orthogonality_error=np.array(orth))
