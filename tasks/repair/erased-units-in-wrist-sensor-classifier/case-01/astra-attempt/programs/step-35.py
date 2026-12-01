# WHY: Test weight-moment prediction using intact biases and downstream summaries; withheld biases are also reconstructed.
import numpy as np
I=np.load("/work/initialization.npz");B=W["W2"];C=W["W3"];D=W["W4"]
L=W["lost_units"].astype(int);K=np.setdiff1d(np.arange(16),L);act=K[np.linalg.norm(B[K],axis=1)>1]
F0=np.load("/work/repair_features.npz")["F"][:,:4]
F=F0/np.linalg.norm(F0,axis=0);Y=B@F
print("active b2/Bsum correlation",np.corrcoef(W["b2"][act],B[act].sum(1))[0,1])
ft=np.load("/work/init_trace_features.npz");sel=np.isin(ft["groups"],["base","gains","upgram","downgram"])
X=ft["X"][:,:,sel];p=sel.sum()
Tb=np.load("/work/provisional_bias_model.npz")["T"]
hk=np.load("/work/downstream_kernels.npz");hi=np.flatnonzero(hk["names"]=="('dD', 40, 'adapt_half', 0)")[0];H0=hk["H"][hi]
records=[]
for j in act:
    k=act[act!=j];xx=X[k].reshape(-1,p)
    co=np.linalg.solve(xx.T@xx+100*np.eye(p),xx.T@B[k].ravel())
    pp=np.einsum("kif,f->ki",X,co)
    bc=np.linalg.solve(Tb[k].T@Tb[k]+np.eye(Tb.shape[1]),Tb[k].T@W["b2"][k])
    bp=Tb@bc;bp[k]=W["b2"][k]
    t=np.c_[bp,bp-I["b2"],C.sum(0),(C-I["W3"]).sum(0),
            C.T@W["b3"],np.linalg.norm(C-I["W3"],axis=0),np.ones(16)]
    t[:,:-1]=(t[:,:-1]-t[k,:-1].mean(0))/t[k,:-1].std(0)
    records.append((k,pp@F,Y[k]-pp[k]@F,t))
configs=[];preds=[];scores=[]
for features in [(0,),(1,),(0,2),(0,3),(0,5),(0,2,5),(0,3,5),(2,),(3,),()]:
    for weight in [0,.1,1,10]:
        if not features and weight!=0:continue
        for const in [0,1]:
            for reg in [.003,.01,.03,.1,.3,1,3,10]:
                P=[]
                for n,j in enumerate(act):
                    k,prior,r,t=records[n]
                    h=H0.copy()+const
                    if features:h+=weight*(t[:,features]@t[:,features].T)/len(features)
                    cf=np.linalg.solve(h[np.ix_(k,k)]+reg*np.eye(len(k)),h[k,j])
                    P.append(prior[j]+cf@r)
                P=np.array(P)
                sc=np.sum((P-Y[act])**2,axis=0)/np.sum(Y[act]**2,axis=0)
                configs.append((str(features),weight,const,reg));preds.append(P);scores.append(sc)
scores=np.array(scores);preds=np.array(preds)
for m in range(4):
    inds=np.argsort(scores[:,m])[:5]
    print("moment",m,[(configs[i],float(scores[i,m])) for i in inds])
np.savez("/work/moment_cv.npz",preds=preds,scores=scores,configs=np.array(configs,dtype=str),
         F=F,act=act)
