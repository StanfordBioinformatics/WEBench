# WHY: Evaluate downstream Gram predictors and conservative row reconstruction using stored weights only.
import numpy as np
D=np.load("/work/source_weights.npz")
B=D["W2"]; C=D["W3"]; E=D["W4"]
active=np.array([1,2,3,5,6,7,8,9,11,12])
masks=np.load("/work/dictionary_diagnostics.npz")["masks"]
J=np.eye(320)-np.ones((320,320))/320
K=J@np.load("/work/summary_weight_kernel.npz")["K"]@J
K*=320/np.trace(K)
Ks={"identity":J,"smooth":K,"mixed":K+10*J}
F=np.c_[np.ones(320),D["b3"],E.T]
Gs={}
Gs["raw"]=C.T@C
for power in [1,2,3,4]:
    w=np.linalg.norm(E-E.mean(0),axis=0)**power
    w/=w.mean()
    Gs["outnorm"+str(power)]=C.T@(w[:,None]*C)
for lam in [.1,1,10]:
    R=lam*np.eye(F.shape[1]);R[0,0]=1e-8
    Cd=F@np.linalg.solve(F.T@F+R,F.T@C)
    Gs["denoise"+str(lam)]=Cd.T@Cd
for name,Q in [("positive",np.maximum(C,0)),("negative",np.minimum(C,0)),
               ("sign",np.tanh(C/.15)),("threshold",np.sign(C)*np.maximum(abs(C)-.15,0))]:
    Gs[name]=Q.T@Q
Gs["class"]=C.T@(E.T@E)@C
q=np.triu_indices(10,1); target=((B[active]-B[active].mean(1,keepdims=True))@(B[active]-B[active].mean(1,keepdims=True)).T)[q]
print("full-known pair correlations")
for name,G in Gs.items():print(name,round(float(np.corrcoef(target,G[np.ix_(active,active)][q])[0,1]),4))
groups={name:[name] for name in Gs}
groups.update({"combined":["raw","denoise1","outnorm2","positive","negative"],
               "small":["raw","denoise1","outnorm2"],
               "all":list(Gs)})
records=[]
for group,names in groups.items():
 for ridge in ([.1,1,10] if len(names)>1 else [1]):
  for kn,KK in Ks.items():
   for reg in [.1,1]:
    er=de=ge=gd=0.;pp=[];yy=[];gp=[];gy=[]
    for test in masks:
      keep=np.setdiff1d(active,test)
      U=B[keep];mu=U.mean(1);Uc=U-mu[:,None]
      z=np.c_[np.ones(len(keep)),C[:,keep].mean(0)]
      cf=np.linalg.solve(z.T@z+np.diag([1e-8,1e-4]),z.T@mu)
      mt=np.c_[np.ones(len(test)),C[:,test].mean(0)]@cf
      pair=np.triu_indices(len(keep),1)
      X=np.array([Gs[n][np.ix_(keep,keep)][pair] for n in names]).T
      xm=X.mean(0);xs=X.std(0)+1e-6
      Z=(X-xm)/xs; y=(Uc@Uc.T)[pair];ym=y.mean()
      coef=np.linalg.solve(Z.T@Z+ridge*np.eye(len(names)),Z.T@(y-ym))
      Xt=np.stack([Gs[n][np.ix_(test,keep)] for n in names],axis=-1)
      cross=((Xt-xm)/xs)@coef+ym
      uk=Uc@KK;gg=uk@Uc.T
      P=cross@np.linalg.solve(gg+reg*np.trace(gg)/len(keep)*np.eye(len(keep)),uk)+mt[:,None]
      Y=B[test]
      er+=np.sum((P-Y)**2);de+=np.sum((Y-Y.mean(1,keepdims=True))**2)
      pp.append(P.ravel());yy.append(Y.ravel())
      gp.append(cross.ravel());gy.append(((Y-Y.mean(1,keepdims=True))@Uc.T).ravel())
    records.append((1-er/de,group,ridge,kn,reg,
                    np.corrcoef(np.concatenate(pp),np.concatenate(yy))[0,1],
                    np.corrcoef(np.concatenate(gp),np.concatenate(gy))[0,1]))
print("best completion results")
for r in sorted(records,reverse=True)[:25]:print(r)
np.savez("/work/rich_gram_tests.npz",records=np.array(records,dtype=str))
np.savez("/work/downstream_grams.npz",**Gs)
