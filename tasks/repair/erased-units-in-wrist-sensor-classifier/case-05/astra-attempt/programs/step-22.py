# WHY: Test the weight-only relation b1 ≈ W2.T @ b2 as an extra reconstruction constraint.
import numpy as np
D=np.load("/work/source_weights.npz");A=D["W1"];B=D["W2"];C=D["W3"];b=D["b2"];a=D["b1"]
active=np.array([1,2,3,5,6,7,8,9,11,12])
masks=np.load("/work/dictionary_diagnostics.npz")["masks"]
print("unit, b2, W3.T b3")
print(np.c_[np.arange(16),b,C.T@D["b3"]])
print("bias-coupling corr",np.corrcoef(a,B.T@b)[0,1])
coeff=np.linalg.lstsq(np.c_[np.ones(320),B[active].T],a,rcond=None)[0][1:]
print("coefficients fitting b1 from known weight rows",coeff)
print("coefficient corr with b2",np.corrcoef(coeff,b[active])[0,1])
J=np.eye(320)-np.ones((320,320))/320
K=J@np.load("/work/summary_weight_kernel.npz")["K"]@J
K*=320/np.trace(K);K+=10*J
Gs=np.load("/work/downstream_grams.npz")
features=np.c_[np.ones(16),C.T@D["b3"]]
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
    bc=np.linalg.lstsq(features[keep],b[keep],rcond=None)[0]
    bt=features[test]@bc
    bases.append((keep,test,Uc,Pc,mt,bt))
records=[]
for mode in ["b2","b3proj","fitted_coeff"]:
 for strength in [0,.01,.03,.1,.3,1,3]:
    er=de=0.;ps=[];ys=[]
    for keep,test,Uc,Pc,mt,bt in bases:
        if mode=="b2":
            zk=b[keep];zt=bt
        elif mode=="b3proj":
            zk=features[keep,1];zt=features[test,1]
        else:
            zk=np.linalg.lstsq(Uc.T,a-a.mean(),rcond=None)[0]
            zcf=np.linalg.lstsq(features[keep],zk,rcond=None)[0]
            zt=features[test]@zcf
        x=zk@Uc
        alpha=x@(a-a.mean())/(x@x+1e-9)
        r=(a-a.mean())/alpha-x
        correction=np.outer(zt,r-zt@Pc)/(zt@zt+.05*np.sum(zk*zk))
        P=Pc+strength*correction
        P=P-P.mean(1,keepdims=True)+mt[:,None]
        Y=B[test];er+=np.sum((P-Y)**2);de+=np.sum((Y-Y.mean(1,keepdims=True))**2)
        ps.append(P.ravel());ys.append(Y.ravel())
    records.append((1-er/de,mode,strength,np.corrcoef(np.concatenate(ps),np.concatenate(ys))[0,1]))
for row in sorted(records,reverse=True)[:15]:print(row)
np.savez("/work/bias_coupling_tests.npz",records=np.array(records,dtype=str))
