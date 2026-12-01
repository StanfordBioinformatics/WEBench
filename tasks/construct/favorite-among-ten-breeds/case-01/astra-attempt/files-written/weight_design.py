
import numpy as np

def spatial_metric(points, rho):
    p=np.asarray(points,dtype=float)
    return rho**np.abs(p[:,None]-p[None,:]).sum(axis=2)

def grid(n, offset=0):
    return np.array([(y+offset,x+offset) for y in range(n) for x in range(n)])

def project_support(w, oldpoints, newpoints, rho):
    # Minimum weighted kernel error, subject to exact preservation of kernel sum.
    oldpoints=np.asarray(oldpoints); newpoints=np.asarray(newpoints)
    C=spatial_metric(newpoints,rho)
    X=rho**np.abs(newpoints[:,None]-oldpoints[None,:]).sum(2)
    F=np.linalg.solve(C,X)
    u=np.linalg.solve(C,np.ones(len(newpoints)))
    F += u[:,None]*(1-F.sum(0))[None,:]/u.sum()
    return np.asarray(w)@F.T

def affine_metric(G, points=None, rho=.65):
    K=G if points is None else np.kron(G,spatial_metric(points,rho))
    M=np.zeros((len(K)+1,len(K)+1))
    M[:-1,:-1]=K; M[-1,-1]=1.
    return M

def rows(w,b):
    return np.concatenate([w.reshape(len(w),-1),b[:,None]],axis=1)

def gram_channels(C,M):
    K=C@M@C.T
    n=np.sqrt(np.maximum(np.diag(K),1e-15))
    K=K/n[:,None]/n[None,:]
    # A fixed positive, regularized weight-alignment metric.
    return .35*np.eye(len(C))+.325*K+.325*np.ones_like(K)

def merge(A, M, count, importance, signed=False, seed=0, restarts=12):
    # Weighted spherical clustering of augmented parameter rows.
    L=np.linalg.cholesky(M+1e-10*np.eye(len(M)))
    E=A@L
    norms=np.sqrt(np.maximum(np.sum(E*E,axis=1),1e-20))
    X=E/norms[:,None]
    raw=A/norms[:,None]
    weight=np.maximum(np.asarray(importance),1e-15)*norms**2
    weight/=weight.sum()
    best=None
    for trial in range(restarts):
        rng=np.random.default_rng(seed+trial)
        chosen=[int(rng.choice(len(A),p=weight))]
        while len(chosen)<count:
            dots=X@X[chosen].T
            sim=(np.abs(dots) if signed else dots).max(1)
            prob=weight*np.maximum(1-sim,0)
            prob[chosen]=0
            if prob.sum()<1e-15:
                chosen.append(next(i for i in range(len(A)) if i not in chosen))
            else:
                chosen.append(int(rng.choice(len(A),p=prob/prob.sum())))
        centers=X[chosen].copy()
        old=None
        for it in range(150):
            dots=X@centers.T
            score=np.abs(dots) if signed else dots
            lab=score.argmax(1)
            sg=np.sign(dots[np.arange(len(A)),lab]) if signed else np.ones(len(A))
            sg[sg==0]=1
            if old is not None and np.array_equal(lab,old[0]) and np.array_equal(sg,old[1]):
                break
            old=(lab.copy(),sg.copy())
            for k in range(count):
                ix=lab==k
                if np.any(ix):
                    v=(weight[ix,None]*sg[ix,None]*X[ix]).sum(0)
                    centers[k]=v/max(np.linalg.norm(v),1e-15)
                else:
                    err=weight*(1-score[np.arange(len(A)),lab])
                    centers[k]=X[int(err.argmax())]
        dots=X@centers.T
        score=np.abs(dots) if signed else dots
        lab=score.argmax(1)
        sg=np.sign(dots[np.arange(len(A)),lab]) if signed else np.ones(len(A))
        sg[sg==0]=1
        loss=float(np.sum(weight*(2-2*score[np.arange(len(A)),lab])))
        if best is None or loss<best[0]:
            best=(loss,lab.copy(),sg.copy())
    loss,lab,sg=best
    C=np.zeros((count,A.shape[1]))
    for k in range(count):
        ix=lab==k
        if not np.any(ix):
            C[k]=raw[k%len(raw)]
        else:
            C[k]=(weight[ix,None]*sg[ix,None]*raw[ix]).sum(0)
        cn=np.sqrt(max(C[k]@M@C[k],1e-20))
        C[k]/=cn
    R=np.zeros((len(A),count))
    R[np.arange(len(A)),lab]=norms
    recon=R@C
    if signed: recon*=sg[:,None]
    err=A-recon
    rel=np.sqrt(np.sum(importance*np.einsum("ij,jk,ik->i",err,M,err))/
                np.sum(importance*norms**2))
    print("merge",len(A),"->",count,"signed",signed,
          "relative weighted parameter error",round(float(rel),4),
          "cluster sizes",np.bincount(lab,minlength=count).tolist())
    return C,R

def normalize(s):
    return s/np.mean(s)

def tensor_transfer(A,C,M,R0,signed=False,ridge=.05):
    # Least squares in the direct sum of constant, vector, and outer-product
    # parameter tensors. These are weight tensors, not activation observations.
    n=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",A,M,A),1e-20))
    U=A/n[:,None]
    OC=U@M@C.T
    CC=C@M@C.T
    if signed:
        Koc=2/3+OC**2/3
        Kcc=2/3+CC**2/3
    else:
        Koc=1/3+OC/2+OC**2/6
        Kcc=1/3+CC/2+CC**2/6
    R=np.linalg.solve(Kcc+ridge*np.eye(len(C)),
                      (n[:,None]*Koc+ridge*R0).T).T
    def loss(B):
        return np.sum(n*n-2*np.sum(B*(n[:,None]*Koc),axis=1)
                      +np.einsum("ij,jk,ik->i",B,Kcc,B))
    print("parameter-tensor transfer loss",round(float(loss(R0)),5),
          "->",round(float(loss(R)),5),
          "negative coefficient fraction",round(float(np.mean(R<0)),3))
    return R

def compressed(A,M,k,sal,seed,signed=False,restarts=16):
    C,R0=merge(A,M,k,sal,signed=signed,seed=seed,restarts=restarts)
    return C,tensor_transfer(A,C,M,R0,signed=signed)
