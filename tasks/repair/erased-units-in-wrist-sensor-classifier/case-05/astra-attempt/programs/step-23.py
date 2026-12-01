# WHY: Evaluate additional cross-layer summary constraints using only known weight tensors and masked-weight errors.
import numpy as np
D=np.load("/work/source_weights.npz");A=D["W1"];B=D["W2"];C=D["W3"];b=D["b2"];a=D["b1"]
active=np.array([1,2,3,5,6,7,8,9,11,12])
masks=np.load("/work/dictionary_diagnostics.npz")["masks"]
J=np.eye(320)-np.ones((320,320))/320
K=J@np.load("/work/summary_weight_kernel.npz")["K"]@J
K*=320/np.trace(K);K+=10*J
Gs=np.load("/work/downstream_grams.npz")
Fbasic=np.c_[a,A[:,:48].mean(1),A[:,48:].mean(1),np.linalg.norm(A,axis=1),
             np.linalg.norm(A[:,:48],axis=1),np.linalg.norm(A[:,48:],axis=1)]
Fall=np.load("/work/summary_weight_kernel.npz")["features"]
Fgroups={"bias":Fbasic[:,:1],"basic":Fbasic,"summary":Fall}
for n,F in Fgroups.items():
    Fgroups[n]=(F-F.mean(0))/np.maximum(F.std(0),1e-8)
Zraw=np.c_[b,C.mean(0),C.T@D["b3"],np.linalg.norm(C,axis=0),np.tanh(C/.1).mean(0)]
zgroups={"bias":[0],"biasmean":[0,1],"meanproj":[1,2],"all":[0,1,2,3,4]}
bases=[]
for test in masks:
 keep=np.setdiff1d(active,test);U=B[keep];mu=U.mean(1);Uc=U-mu[:,None]
 z=np.c_[np.ones(len(keep)),C[:,keep].mean(0)]
 cf=np.linalg.solve(z.T@z+np.diag([1e-8,1e-4]),z.T@mu)
 mt=np.c_[np.ones(len(test)),C[:,test].mean(0)]@cf
 pair=np.triu_indices(len(keep),1);cross=[]
 for name in ["sign","denoise1","raw"]:
    G=Gs[name];x=G[np.ix_(keep,keep)][pair];y=(Uc@Uc.T)[pair]
    xs=x.std()+1e-8;zz=(x-x.mean())/xs
    slope=zz@(y-y.mean())/(zz@zz+1)
    cross.append((G[np.ix_(test,keep)]-x.mean())/xs*slope+y.mean())
 cross=.4*cross[0]+.4*cross[1]+.2*cross[2]
 uk=Uc@K;gg=uk@Uc.T
 Pc=cross@np.linalg.solve(gg+.1*np.trace(gg)/len(keep)*np.eye(len(keep)),uk)
 Z=Zraw.copy()
 zp=np.c_[np.ones(len(keep)),Z[keep,2]]
 bp=np.linalg.lstsq(zp,b[keep],rcond=None)[0]
 Z[test,0]=np.c_[np.ones(len(test)),Z[test,2]]@bp
 Z=(Z-Z[keep].mean(0))/Z[keep].std(0)
 bases.append((keep,test,Uc,Pc,mt,Z))
records=[]
for fn,F in Fgroups.items():
 for zn,cols in zgroups.items():
  for loadridge in [.1,1,10]:
   for outreg in [.1,1,10]:
    for strength in [.03,.1,.3,1]:
     er=de=0.;ps=[];ys=[]
     for keep,test,Uc,Pc,mt,Z in bases:
      T=np.linalg.solve(Uc@Uc.T+.1*np.eye(len(keep)),Uc@F)
      Zk=np.c_[np.ones(len(keep)),Z[np.ix_(keep,cols)]]
      Zt=np.c_[np.ones(len(test)),Z[np.ix_(test,cols)]]
      R=loadridge*np.eye(Zk.shape[1]);R[0,0]=1e-8
      Tt=Zt@np.linalg.solve(Zk.T@Zk+R,Zk.T@T)
      residual=F-Uc.T@T-Pc.T@Tt
      reg=outreg*np.trace(Tt@Tt.T)/len(test)+1e-8
      correction=np.linalg.solve(Tt@Tt.T+reg*np.eye(len(test)),Tt@residual.T)
      P=Pc+strength*correction
      P=P-P.mean(1,keepdims=True)+mt[:,None]
      Y=B[test];er+=np.sum((P-Y)**2);de+=np.sum((Y-Y.mean(1,keepdims=True))**2)
      ps.append(P.ravel());ys.append(Y.ravel())
     records.append((1-er/de,fn,zn,loadridge,outreg,strength,np.corrcoef(np.concatenate(ps),np.concatenate(ys))[0,1]))
for row in sorted(records,reverse=True)[:20]:print(row)
np.savez("/work/summary_coupling_tests.npz",records=np.array(records,dtype=str))
