# WHY: Select a cross-layer completion formula using only errors against surviving weight rows.
import numpy as np
D=np.load("/work/source_weights.npz"); B=D["W2"]; C=D["W3"]; E=D["W4"]
active=np.array([1,2,3,5,6,7,8,9,11,12])
masks=np.load("/work/dictionary_diagnostics.npz")["masks"]
H=np.eye(320)-np.ones((320,320))/320
Ks={"identity":H}
for name,path in [("raw","/work/best_weight_kernel.npz"),("summary","/work/summary_weight_kernel.npz")]:
    K=H@np.load(path)["K"]@H
    K*=320/np.trace(K)
    for mix in [0,.1,1,10]:
        Ks[name+str(mix)]=K+mix*H
F=np.c_[np.ones(320),D["b3"],E.T]
Cs={"raw":C,"center":C-C.mean(0)}
for lam in [.1,1,10]:
    R=lam*np.eye(F.shape[1]);R[0,0]=1e-8
    Cs["denoise"+str(lam)]=F@np.linalg.solve(F.T@F+R,F.T@C)
# These are directions derived from weights, not input samples.
V=np.c_[D["W1"],D["b1"],np.linalg.norm(D["W1"],axis=1)]
V/=np.maximum(np.linalg.norm(V,axis=0),1e-12)
results=[]
for cname,Q in Cs.items():
    for center in [False,True]:
        Qc=Q-Q.mean(0) if center else Q
        G=Qc.T@Qc
        for kn,K in Ks.items():
            for reg in [.01,.1,1,10]:
                err=den=ge=gd=0; preds=[]; trues=[]
                for test in masks:
                    keep=np.setdiff1d(active,test)
                    U=B[keep]; mu=U.mean(1); Uc=U-mu[:,None]
                    # Predict row means from W3 column means.
                    Z=np.c_[np.ones(len(keep)),C[:,keep].mean(0)]
                    coef=np.linalg.solve(Z.T@Z+np.diag([1e-10,1e-4]),Z.T@mu)
                    mt=np.c_[np.ones(len(test)),C[:,test].mean(0)]@coef
                    pair=np.triu_indices(len(keep),1)
                    g=G[np.ix_(keep,keep)][pair]
                    target=(Uc@Uc.T)[pair]
                    z=np.c_[g,np.ones(len(g))]
                    coefg=np.linalg.solve(z.T@z+np.diag([.1,1e-8]),z.T@target)
                    cross=coefg[0]*G[np.ix_(test,keep)]+coefg[1]
                    uk=Uc@K; gg=uk@Uc.T
                    lam=reg*np.trace(gg)/len(keep)
                    P=cross@np.linalg.solve(gg+lam*np.eye(len(keep)),uk)+mt[:,None]
                    Y=B[test]
                    err+=np.sum((P-Y)**2); den+=np.sum((Y-Y.mean(1,keepdims=True))**2)
                    ge+=np.sum(((P-Y)@V)**2); gd+=np.sum((Y@V)**2)
                    preds.append(P.ravel());trues.append(Y.ravel())
                results.append((1-err/den,1-ge/gd,cname,center,kn,reg,
                                np.corrcoef(np.concatenate(preds),np.concatenate(trues))[0,1]))
print("best entrywise")
for r in sorted(results,reverse=True)[:18]:print(r)
print("best projected-weight score")
for r in sorted(results,key=lambda x:x[1],reverse=True)[:12]:print(r)
np.savez("/work/completion_settings.npz",records=np.array(results,dtype=str))
