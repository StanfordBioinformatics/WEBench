# WHY: Add trace-contraction penalties to the weight-tensor objective for scale robustness, then optimize and select by weights alone.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"; os.environ["OMP_NUM_THREADS"]="2"
code=open("/work/fit_balanced.py").read()
prefix=code[:code.index("def calc(")]
prefix=prefix.replace("ridge=1e-6","ridge=1e-6")
tail=code[code.index("def initialization("):]
tail=tail.replace("[(-1.0,4.0)]*20","[(-1.0,8.0)]*20")
body=r'''
terms=[(n,n-1,1.0) for n in range(1,N+1)]
terms += [(0,n-1,1.0) for n in range(2,N+1,2)]
const=sum(w*np.sum((Z[i].T@Z[i])*R**p) for p,i,w in terms)
def calc(x,details=False):
    X=x[:2560].reshape(20,128); t=x[2560:]
    norm=np.linalg.norm(X,axis=1,keepdims=True); V=X/norm
    c,dc,mut=coeff(t)
    P=U@V.T; Q=V@V.T
    PP=[np.ones_like(P)]; QQ=[np.ones_like(Q)]
    for n in range(1,N+1):
        PP.append(PP[-1]*P); QQ.append(QQ[-1]*Q)
    K=ridge*np.eye(20); H=np.zeros((128,20))
    for p,i,w in terms:
        a=c[i]; z=Z[i]
        K+=w*np.outer(a,a)*QQ[p]
        H+=w*(z@PP[p])*a[None,:]
    fac=cho_factor(K,lower=True,check_finite=False)
    B=cho_solve(fac,H.T,check_finite=False).T
    BB=B.T@B
    loss=const-np.sum(H*B)
    DP=np.zeros_like(P); DQ=np.zeros_like(Q); gt=np.zeros(20)
    for p,i,w in terms:
        z=Z[i]; a=c[i]; da=dc[i]
        ZB=z.T@B
        if p:
            DP+=-2*w*p*PP[p-1]*ZB*a[None,:]
            DQ+=w*p*QQ[p-1]*BB*np.outer(a,a)
        ga=-2*np.sum(ZB*PP[p],axis=0)+2*(BB*QQ[p])@a
        gt+=w*ga*da
    G=DP.T@U+2*DQ@V
    G=(G-np.sum(G*V,axis=1,keepdims=True)*V)/norm
    if details:
        H0=np.zeros((128,20))
        for p,i,w in terms:
            H0+=w*((F*cs[i][None,:])@PP[p])*c[i][None,:]
        Bout=cho_solve(fac,H0.T,check_finite=False).T
        losses=[]
        for p,i,w in terms:
            z=Z[i]; a=c[i]
            losses.append(float(w*(np.sum((z.T@z)*R**p)
                -2*np.sum((z.T@B)*PP[p]*a[None,:])
                +np.sum(BB*QQ[p]*np.outer(a,a)))))
        return loss,V,Bout,t,mut,np.array(losses)
    return loss,np.r_[G.ravel(),gt]
'''
full=prefix+body+tail
open("/work/fit_robust.py","w").write(full)
exec(full)
prior=np.load("/work/balanced_best.npz")
x0=np.r_[prior["V"].ravel(),prior["t"]]
print("Expanded objective of prior factorization",calc(x0)[0],
      "source tensor normsq",const,flush=True)
rng=np.random.default_rng(421)
dr=rng.normal(size=x0.shape); dr/=np.linalg.norm(dr)
f,g=calc(x0); eps=1e-5
print("Gradient check",(calc(x0+eps*dr)[0]-calc(x0-eps*dr)[0])/(2*eps),g@dr,flush=True)
starts=[("prior",x0)]
starts += [(str(seed),initialization(seed)) for seed in range(201,233)]
best=None
for tag,init in starts:
    rr=minimize(calc,init,jac=True,bounds=bounds,method="L-BFGS-B",
        options={"maxiter":1800,"ftol":1e-12,"gtol":1e-6,"maxls":30,"maxcor":25})
    loss,V,B,t,mut,losses=calc(rr.x,True)
    if best is None or loss<best[0]:
        best=(loss,tag)
        np.savez("/work/robust_best.npz",V=V,B=B,t=t,mut=mut,loss=loss,losses=losses)
        print("New best",tag,"iters",rr.nit,"objective",loss,
              "degree1/2/higher/trace",
              np.round([losses[0],losses[1],losses[2:N].sum(),losses[N:].sum()],5),
              "offset range",np.round([t.min(),np.median(t),t.max()],3),flush=True)
print("Final minimum weight objective",best)
