# WHY: Test coupled Gram and norm completion on masked surviving weights, using no network behavior.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz")
A=D["W1"]; B=D["W2"]; C=D["W3"]; E=D["W4"]
active=np.array([1,2,3,5,6,7,8,9,11,12]); dead=np.array([4,10])
masks=np.load("/work/dictionary_diagnostics.npz")["masks"][:6]
J=np.eye(320)-np.ones((320,320))/320
K1=J@np.load("/work/summary_weight_kernel.npz")["K"]@J
K2=J@np.c_[A,2*D["b1"]]@np.c_[A,2*D["b1"]].T@J
p=np.triu_indices(320,1)
features=np.c_[K1[p],K2[p]]
features/=np.linalg.norm(features,axis=0)
Ks=[K1/np.linalg.norm(K1[p]),K2/np.linalg.norm(K2[p])]
NF=np.c_[np.ones(320),np.sum(abs(A),axis=1),D["b1"]**2,np.linalg.norm(A,axis=1)]
F=np.c_[np.ones(320),D["b3"],E.T]
R=np.eye(F.shape[1]);R[0,0]=1e-8
Cd=F@np.linalg.solve(F.T@F+R,F.T@C)
configs=[]
for cname,Q in [("raw",C),("denoise",Cd)]:
  G=Q.T@Q
  for cw in [.03,.1,.3,1,3]:
    for nw in [0,10,100]:
      err=den=0.; allpred=[]; alltrue=[]; nits=[]
      for mi,test in enumerate(masks):
        keep=np.setdiff1d(active,test); U=B[keep]; mu=U.mean(1); U=U-mu[:,None]
        Z=np.c_[np.ones(len(keep)),C[:,keep].mean(0)]
        cf=np.linalg.solve(Z.T@Z+np.diag([1e-8,1e-4]),Z.T@mu)
        mt=np.c_[np.ones(len(test)),C[:,test].mean(0)]@cf
        pair=np.triu_indices(len(keep),1)
        z=np.c_[G[np.ix_(keep,keep)][pair],np.ones(len(pair[0]))]
        cg=np.linalg.solve(z.T@z+np.diag([.1,1e-8]),z.T@(U@U.T)[pair])
        cross=cg[0]*G[np.ix_(test,keep)]+cg[1]
        gmm=cg[0]*G[np.ix_(test,test)]+cg[1]
        avail=np.r_[keep,dead]
        zdiag=np.c_[np.ones(len(avail)),np.diag(G)[avail]]
        cdiag=np.linalg.lstsq(zdiag,np.sum(B[avail]**2,axis=1),rcond=None)[0]
        diag=np.clip(np.c_[np.ones(len(test)),np.diag(G)[test]]@cdiag-320*mt**2,.5,12)
        np.fill_diagonal(gmm,diag)
        knowncol=U.T@U
        hc=np.linalg.solve(features.T@features+.1*np.eye(2),features.T@knowncol[p])*(len(active)/len(keep))
        H=hc[0]*Ks[0]+hc[1]*Ks[1]
        total=(len(active)/len(keep))*NF@np.linalg.lstsq(NF,np.sum(U*U,axis=0),rcond=None)[0]
        residual=np.maximum(total-np.sum(U*U,axis=0),.005)
        # The diagonal energy term is treated separately.
        np.fill_diagonal(H,total)
        HR=H-knowncol
        P0=cross@np.linalg.solve(U@U.T+.3*np.eye(len(keep)),U)
        rng=np.random.RandomState(101+mi)
        P0=P0+rng.normal(0,.02,P0.shape)
        def obj(v):
            M=v.reshape(len(test),320)
            mm=M@M.T; cr=M@U.T-cross
            ce=np.sum(M*M,axis=0)-residual
            means=M.mean(1)
            value=np.sum((mm-gmm)**2)+2*np.sum(cr*cr)
            value+=cw*(np.sum(mm*mm)-2*np.sum((M@HR)*M))
            value+=nw*np.sum(ce*ce)+10000*np.sum(means*means)
            grad=4*((mm-gmm)@M+cr@U)+4*cw*(mm@M-M@HR)
            grad+=4*nw*M*ce[None,:]+(20000/320)*means[:,None]
            return value,grad.ravel()
        opt=minimize(obj,P0.ravel(),jac=True,method="L-BFGS-B",options={"maxiter":150,"ftol":1e-8})
        P=opt.x.reshape(len(test),320)+mt[:,None]; Y=B[test]
        err+=np.sum((P-Y)**2);den+=np.sum((Y-Y.mean(1,keepdims=True))**2)
        allpred.append(P.ravel());alltrue.append(Y.ravel());nits.append(opt.nit)
      configs.append((1-err/den,cname,cw,nw,np.corrcoef(np.concatenate(allpred),np.concatenate(alltrue))[0,1],np.mean(nits)))
for row in sorted(configs,reverse=True)[:20]:print(row)
np.savez("/work/nonlinear_completion_tests.npz",records=np.array(configs,dtype=str))
