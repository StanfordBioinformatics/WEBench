# WHY: Test a linear matrix-intertwining completion objective on masked weight rows, without evaluating inputs.
import numpy as np
D=np.load("/work/source_weights.npz"); A=D["W1"]; B=D["W2"]; C=D["W3"]
active=np.array([1,2,3,5,6,7,8,9,11,12]); dead=np.array([4,10])
masks=np.load("/work/dictionary_diagnostics.npz")["masks"][:8]
J=np.eye(320)-np.ones((320,320))/320
kernels={
 "summary":J@np.load("/work/summary_weight_kernel.npz")["K"]@J,
 "raw":J@np.c_[A,2*D["b1"]]@np.c_[A,2*D["b1"]].T@J,
}
eigens={}
for n,H in kernels.items():
    s,V=np.linalg.eigh(H);s=np.maximum(s,0);s/=s.max()
    eigens[n]=(s,V)
Gs=np.load("/work/downstream_grams.npz")
cache={}
for gn in ["raw","sign","denoise1"]:
 G=Gs[gn]
 for mi,test in enumerate(masks):
    keep=np.setdiff1d(active,test); U=B[keep];mu=U.mean(1);U=U-mu[:,None]
    z=np.c_[np.ones(len(keep)),C[:,keep].mean(0)]
    cf=np.linalg.solve(z.T@z+np.diag([1e-8,1e-4]),z.T@mu)
    mt=np.c_[np.ones(len(test)),C[:,test].mean(0)]@cf
    pair=np.triu_indices(len(keep),1)
    z=np.c_[G[np.ix_(keep,keep)][pair],np.ones(len(pair[0]))]
    cg=np.linalg.solve(z.T@z+np.diag([.1,1e-8]),z.T@(U@U.T)[pair])
    gg=cg[0]*G+cg[1]
    avail=np.r_[keep,dead]
    zd=np.c_[np.ones(len(avail)),np.diag(G)[avail]]
    cd=np.linalg.lstsq(zd,np.sum(B[avail]**2,axis=1),rcond=None)[0]
    diag=np.clip(np.c_[np.ones(len(test)),np.diag(G)[test]]@cd-320*mt**2,.5,12)
    np.fill_diagonal(gg,0)
    gg[keep,keep]=np.sum(U*U,axis=1);gg[test,test]=diag
    cache[gn,mi]=(keep,test,U,mt,gg)
records=[]
for hn,(s,V) in eigens.items():
 for gn in ["raw","sign","denoise1"]:
  for scale in [0,2,5,10,20]:
   for offset in [0,2,5]:
    h=scale*s+offset
    for reg in [1,10,100]:
     err=den=0.;ps=[];ys=[]
     for mi in range(len(masks)):
      keep,test,U,mt,G=cache[gn,mi]
      Gkk=G[np.ix_(keep,keep)];Gkm=G[np.ix_(keep,test)];Gmm=G[np.ix_(test,test)]
      UV=U@V
      Rknown=UV*h[None,:]-Gkk@UV
      Q=h[:,None,None]*np.eye(len(test))[None,:,:]-Gmm[None,:,:]
      lhs=Gkm.T@Gkm+np.einsum("nij,njk->nik",Q,Q)+reg*np.eye(len(test))
      rhs=(Gkm.T@Rknown).T+np.einsum("nij,nj->ni",Q,(Gkm.T@UV).T)
      MV=np.linalg.solve(lhs,rhs[:,:,None])[:,:,0].T
      P=MV@V.T+mt[:,None];Y=B[test]
      err+=np.sum((P-Y)**2);den+=np.sum((Y-Y.mean(1,keepdims=True))**2)
      ps.append(P.ravel());ys.append(Y.ravel())
     records.append((1-err/den,hn,gn,scale,offset,reg,np.corrcoef(np.concatenate(ps),np.concatenate(ys))[0,1]))
for r in sorted(records,reverse=True)[:20]:print(r)
np.savez("/work/intertwining_tests.npz",records=np.array(records,dtype=str))
