# WHY: Solve a bias/Gram consistency system and validate its row correction against masked stored weights.
import numpy as np
D=np.load("/work/source_weights.npz");B=D["W2"];C=D["W3"];b=D["b2"];a=D["b1"]
active=np.array([1,2,3,5,6,7,8,9,11,12]);masks=np.load("/work/dictionary_diagnostics.npz")["masks"]
J=np.eye(320)-np.ones((320,320))/320
K=J@np.load("/work/summary_weight_kernel.npz")["K"]@J
K*=320/np.trace(K);K+=10*J
Gs=np.load("/work/downstream_grams.npz")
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
 cp=C.T@D["b3"];bp=np.linalg.lstsq(np.c_[np.ones(len(keep)),cp[keep]],b[keep],rcond=None)[0]
 bt=np.c_[np.ones(len(test)),cp[test]]@bp
 bases.append((keep,test,Uc,Pc,mt,bt,cross))
records=[]
for ridge in [.01,.1,1,10,100]:
 for strength in [.01,.03,.1,.3,1]:
  er=de=0.;ps=[];ys=[]
  for keep,test,Uc,Pc,mt,bt,cross in bases:
    Gkk=Uc@Uc.T;Gkm=cross.T
    Z=np.c_[Gkk@b[keep]+Gkm@bt,Gkk.sum(1)+Gkm.sum(1),Gkm]
    R=np.diag(np.r_[.1,.1,np.full(len(test),ridge)])
    prior=np.r_[1.,.1,np.zeros(len(test))]
    theta=np.linalg.solve(Z.T@Z+R,Z.T@(Uc@(a-a.mean()))+R@prior)
    ck=theta[0]*b[keep]+theta[1]
    ct=theta[0]*bt+theta[1]+theta[2:]
    residual=a-a.mean()-ck@Uc-ct@Pc
    correction=np.outer(ct,residual)/(ct@ct+.05*(ck@ck)+1e-8)
    P=Pc+strength*correction
    P=P-P.mean(1,keepdims=True)+mt[:,None]
    Y=B[test];er+=np.sum((P-Y)**2);de+=np.sum((Y-Y.mean(1,keepdims=True))**2)
    ps.append(P.ravel());ys.append(Y.ravel())
  records.append((1-er/de,ridge,strength,np.corrcoef(np.concatenate(ps),np.concatenate(ys))[0,1]))
for row in sorted(records,reverse=True)[:15]:print(row)
np.savez("/work/joint_bias_gram_tests.npz",records=np.array(records,dtype=str))
