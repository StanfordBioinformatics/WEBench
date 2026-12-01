# WHY: Optimize a decomposition of compiled weight tensors into static attention
# kernels and low-rank channel matrices. The objective contains weights only,
# not examples, network outputs, activations, or EXECUTE results.
import numpy as np, scipy.linalg as la, time
from scipy.optimize import minimize
from scipy.special import softmax
Wm=np.load("/work/prefix_weight_target.npy")
pd=np.load("/work/prefix_design.npz")
Z=pd["Z"]; rows=len(pd["unit_weight"]); nc=32
norm2=float(np.sum(Wm*Wm))
I=np.eye(64).reshape(-1)
ridge=1e-4
start=time.time()
rc=np.array([(r,c) for r in range(8) for c in range(8)],dtype=float)-3.5
Zpin=np.linalg.pinv(Z)
theta=[]
for sy,sx,dy,dx in ((.5,.5,-.4,-.4),(1.1,1.1,0,0),(.7,2.1,0,0),(2.1,.7,0,0)):
    score=-.5*((rc[None,:,0]-rc[:,None,0]-dy)/sy)**2-.5*((rc[None,:,1]-rc[:,None,1]-dx)/sx)**2
    T=Zpin@score@Zpin.T
    T[:,0]=0
    theta.append(T[:,1:])
theta=np.array(theta)
def patterns(x):
    T=np.zeros((4,8,8)); T[:,:,1:]=x.reshape(4,8,7)
    A=softmax(np.einsum("pi,hij,qj->hpq",Z,T,Z),axis=2)
    B=np.column_stack((I,A.reshape(4,-1).T))
    return T,A,B
def scoregrad(A,gradB):
    ga=gradB[:,1:].T.reshape(4,64,64)
    gs=A*(ga-(ga*A).sum(2,keepdims=True))
    gt=np.einsum("pi,hpq,qj->hij",Z,gs,Z)
    return gt[:,:,1:].ravel()
calls=0
def freefun(x):
    global calls
    T,A,B=patterns(x)
    G=B.T@B+ridge*np.eye(5)
    H=B.T@Wm
    C=np.linalg.solve(G,H)
    val=(norm2-np.sum(H*C))/norm2
    gradB=2*(B@(C@C.T)-Wm@C.T)/norm2
    calls+=1
    if calls%50==0: print("free factor iteration",calls,"relative squared coefficient error",round(val,6),flush=True)
    return val,scoregrad(A,gradB)
res=minimize(freefun,theta.ravel(),jac=True,method="L-BFGS-B",
             bounds=[(-50,50)]*theta.size,
             options={"maxiter":240,"ftol":2e-10,"gtol":2e-6,"maxls":25})
theta=res.x.reshape(4,8,7)
T,A,B=patterns(theta)
G=B.T@B+ridge*np.eye(5); HH=(B.T@Wm).reshape(5,rows,nc)
C=np.linalg.solve(G,HH.reshape(5,-1)).reshape(5,rows,nc)
print("free spatial coefficient error",round(float(res.fun),6),"seconds",round(time.time()-start,2),flush=True)
# Shared 48-dimensional token representation, with four rank-16 head matrices.
cat=np.concatenate([C[h]*np.sqrt(G[h,h]) for h in range(5)],axis=1)
U,_,_=la.svd(cat,full_matrices=False); U=U[:,:48]
X=np.array([U.T@C[h] for h in range(5)])
def lowrank16(M):
    u,s,v=la.svd(M,full_matrices=False)
    return (u[:,:16]*s[:16])@v[:16]
for h in range(1,5): X[h]=lowrank16(X[h])
def fitcoeff(B,U,X,iterations):
    G=B.T@B+ridge*np.eye(5)
    H=(B.T@Wm).reshape(5,rows,nc)
    for it in range(iterations):
        mats=np.array([U@x for x in X])
        for h in range(5):
            residual=(H[h]-np.einsum("h,hij->ij",G[h],mats)+G[h,h]*mats[h])/G[h,h]
            x=U.T@residual
            if h: x=lowrank16(x)
            X[h]=x; mats[h]=U@x
        lhs=np.einsum("ab,aic,bjc->ij",G,X,X)
        rhs=np.einsum("aoc,aic->oi",H,X)
        newU=rhs@np.linalg.pinv(lhs,rcond=1e-11)
        U,R=la.qr(newU,mode="economic")
        X=np.einsum("ij,hjk->hik",R,X)
    return U,X
for outer in range(7):
    T,A,B=patterns(theta)
    U,X=fitcoeff(B,U,X,40 if outer==0 else 20)
    Cnow=np.array([U@x for x in X]).reshape(5,-1)
    cc=Cnow@Cnow.T; wc=Wm@Cnow.T
    def fixedfun(x):
        _,aa,bb=patterns(x)
        val=(norm2-2*np.sum(bb*wc)+np.sum((bb.T@bb)*cc))/norm2
        gradB=2*(bb@cc-wc)/norm2
        return val,scoregrad(aa,gradB)
    rr=minimize(fixedfun,theta.ravel(),jac=True,method="L-BFGS-B",
                bounds=[(-50,50)]*theta.size,
                options={"maxiter":90,"ftol":2e-10,"gtol":1e-6,"maxls":25})
    theta=rr.x.reshape(4,8,7)
    print("constrained outer",outer,"relative squared coefficient error",
          round(float(rr.fun),6),"seconds",round(time.time()-start,2),flush=True)
T,A,B=patterns(theta)
U,X=fitcoeff(B,U,X,80)
Cnow=np.array([U@x for x in X]).reshape(5,-1)
residual=Wm-B@Cnow
print("FINAL relative coefficient error",np.linalg.norm(residual)/np.linalg.norm(Wm))
print("residual channel map condition",np.linalg.cond(X[0]))
print("head mean attention entropy",np.round(-(A*np.log(np.maximum(A,1e-300))).sum(2).mean(1),3))
np.savez("/work/attention_design.npz",theta=T,U=U,X=X,A=A)
