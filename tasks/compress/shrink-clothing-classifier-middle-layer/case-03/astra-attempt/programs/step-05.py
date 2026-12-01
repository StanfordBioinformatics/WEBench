# WHY: Solve a rank-constrained least-squares problem between weight tensors only.
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg
w=np.load("/work/source_weights.npz")
d=np.load("/work/weight_metrics.npz")
W2,b2=w["W2"],w["b2"]
Cs,Fs,ms,mix=[d[k] for k in ("C","F","m","mix")]
n,r=128,6
Fbar=np.einsum("s,sij->ij",mix,Fs)
Fbar_inv=np.linalg.inv(Fbar)
Ss=Cs+np.einsum("si,sj->sij",ms,ms)
Sbar=np.einsum("s,sij->ij",mix,Ss)
Sbar_inv=np.linalg.inv(Sbar)

def bp_for(A,B):
    E=W2-A@B
    rhs=sum(p*(F@(E@m)) for p,F,m in zip(mix,Fs,ms))
    return b2+Fbar_inv@rhs

def objective(A,B,bp):
    E=W2-A@B
    total=0.
    for p,F,C,m in zip(mix,Fs,Cs,ms):
        e=E@m+b2-bp
        total+=p*(np.sum((F@E)*(E@C))+e@F@e)
    return float(total)

def spd_inv(M):
    M=(M+M.T)/2
    return np.linalg.inv(M+1e-12*np.trace(M)/len(M)*np.eye(len(M)))

def optimize(A,B,steps=100):
    A=A.copy(); B=B.copy()
    bp=bp_for(A,B)
    old=objective(A,B,bp)
    history=[old]
    for it in range(steps):
        # Joint update for A and the free bias displacement.
        Rs=[]; Ns=[]
        for C,S,m in zip(Cs,Ss,ms):
            bm=B@m
            R=np.zeros((r+1,r+1))
            R[:r,:r]=B@S@B.T
            R[:r,r]=bm; R[r,:r]=bm; R[r,r]=1.
            N=np.column_stack([W2@S@B.T,W2@m])
            Rs.append(R); Ns.append(N)
        rhs=sum(p*(F@N) for p,F,N in zip(mix,Fs,Ns))
        Rbar=sum(p*R for p,R in zip(mix,Rs))
        Ri=spd_inv(Rbar)
        def mv(v):
            Z=v.reshape(n,r+1)
            return sum(p*(F@Z@R) for p,F,R in zip(mix,Fs,Rs)).ravel()
        def prec(v):
            return (Fbar_inv@v.reshape(n,r+1)@Ri).ravel()
        op=LinearOperator((n*(r+1),n*(r+1)),matvec=mv,dtype=float)
        pre=LinearOperator(op.shape,matvec=prec,dtype=float)
        x,info=cg(op,rhs.ravel(),x0=np.column_stack([A,bp-b2]).ravel(),
                  M=pre,rtol=1e-10,atol=0,maxiter=250)
        if info: raise RuntimeError(("A solve",info))
        A=x.reshape(n,r+1)[:,:r]
        bp=b2+x.reshape(n,r+1)[:,r]
        A,R=np.linalg.qr(A,mode="reduced"); B=R@B

        Hs=[A.T@F@A for F in Fs]
        rhs=sum(p*(A.T@F@(W2@S-np.outer(bp-b2,m)))
                for p,F,S,m in zip(mix,Fs,Ss,ms))
        Hbar=sum(p*H for p,H in zip(mix,Hs))
        Hi=spd_inv(Hbar)
        def mvB(v):
            Z=v.reshape(r,n)
            return sum(p*(H@Z@S) for p,H,S in zip(mix,Hs,Ss)).ravel()
        def precB(v):
            return (Hi@v.reshape(r,n)@Sbar_inv).ravel()
        opB=LinearOperator((r*n,r*n),matvec=mvB,dtype=float)
        preB=LinearOperator(opB.shape,matvec=precB,dtype=float)
        x,info=cg(opB,rhs.ravel(),x0=B.ravel(),M=preB,
                  rtol=1e-10,atol=0,maxiter=250)
        if info: raise RuntimeError(("B solve",info))
        B=x.reshape(r,n)
        bp=bp_for(A,B)
        val=objective(A,B,bp)
        history.append(val)
        if it%20==0: print(" iteration",it+1,"weight objective",val)
        if val>old+1e-7: raise RuntimeError("objective increased")
        if old-val<1e-10*max(1.,old):
            break
        old=val
    # Balanced factors improve float32 evaluation conditioning.
    U,s,Vt=np.linalg.svd(A@B,full_matrices=False)
    A=U[:,:r]*np.sqrt(s[:r])
    B=np.sqrt(s[:r])[:,None]*Vt[:r]
    return A,B,bp,np.array(history)

starts=[]
for name in ["weighted_svd","plain_svd"]:
    z=np.load("/work/"+name+".npz")
    starts.append((name,z["A"],z["B"]))
# A distinct deterministic initialization uses the first five and seventh weighted modes.
Cbar=np.einsum("s,sij->ij",mix,Cs)
def power(M,p):
    e,U=np.linalg.eigh((M+M.T)/2)
    return (U*np.maximum(e,1e-12)**p)@U.T
Cr,Fr=power(Cbar,.5),power(Fbar,.5)
U,s,Vt=np.linalg.svd(Fr@W2@Cr,full_matrices=False)
ix=np.array([0,1,2,3,4,6])
starts.append(("alternate_mode",power(Fbar,-.5)@(U[:,ix]*np.sqrt(s[ix])),
               (np.sqrt(s[ix])[:,None]*Vt[ix])@power(Cbar,-.5)))
best=None
for name,A,B in starts:
    print("start",name,"initial objective",objective(A,B,bp_for(A,B)))
    A,B,bp,h=optimize(A,B)
    val=objective(A,B,bp)
    np.savez("/work/optimized_"+name+".npz",A=A,B=B,b2p=bp)
    print("finished",name,"iterations",len(h)-1,"objective",val)
    if best is None or val<best[0]:
        best=(val,A,B,bp,name)
val,A,B,bp,name=best
np.savez("/work/answer.npz",A=A.astype(np.float64),B=B.astype(np.float64),
         b2p=bp.astype(np.float64))
print("SELECTED BY WEIGHT OBJECTIVE ONLY:",name,val)
print("bias norm",np.linalg.norm(bp),"product singular values",
      np.linalg.svd(A@B,compute_uv=False)[:8])
for name in ["plain_svd","weighted_svd"]:
    z=np.load("/work/"+name+".npz")
    print(name,"weight objective",objective(z["A"],z["B"],z["b2p"]))
