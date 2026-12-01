# WHY: Test bias-flow consistency as an algebraic correction to missing weight rows.
import numpy as np
I=np.load("/work/initialization.npz")
A=W["W1"];B=W["W2"];C=W["W3"];D=W["W4"]
L=W["lost_units"].astype(int);K=np.setdiff1d(np.arange(16),L);act=K[np.linalg.norm(B[K],axis=1)>1]
f=np.load("/work/init_trace_features.npz");sel=np.isin(f["groups"],["base","gains","upgram","downgram"])
X=f["X"][:,:,sel];p=sel.sum()
u,s,v=np.linalg.svd(D-D.mean(0),full_matrices=False)
Z=(v@(C-I["W3"])).T;H=Z@Z.T;H/=np.mean(np.diag(H)[act])
S=np.load("/work/upstream_smoother.npz")["S"]
F=np.load("/work/repair_features.npz")["F"];F=F/np.linalg.norm(F,axis=0)
Tb=np.load("/work/provisional_bias_model.npz")["T"]
baselines=[];states=[]
for j in act:
    k=act[act!=j];allk=K[K!=j];m=np.r_[L,j]
    xx=X[k].reshape(-1,p)
    co=np.linalg.solve(xx.T@xx+100*np.eye(p),xx.T@B[k].ravel())
    P=np.einsum("kif,f->ki",X,co)
    cf=np.linalg.solve(H[np.ix_(k,k)]+.1*np.eye(len(k)),H[np.ix_(k,m)]).T
    P[m]+=cf@(B[k]-P[k])@S
    P[allk]=B[allk]
    bc=np.linalg.solve(Tb[k].T@Tb[k]+np.eye(Tb.shape[1]),Tb[k].T@W["b2"][k])
    bp=Tb@bc;bp[allk]=W["b2"][allk]
    baselines.append(P[j].copy());states.append((P,m,bp))
np.savez("/work/biasflow_baselines.npz",Ps=np.array([q[0] for q in states]),
         ms=np.array([q[1] for q in states]),bps=np.array([q[2] for q in states]),act=act)
results=[];preds=[];cfgs=[]
for uname in ["bias","dbias","Cb3","C0db3","dCdb3"]:
    for fname,ff in [("b1",W["b1"]),("db1",W["b1"]-I["b1"]),
                     ("b1-2b10",W["b1"]-2*I["b1"])]:
        for shrink in [0,.1,.25,.5,1,2]:
            Pout=[]
            for q,j in enumerate(act):
                P,m,bp=states[q]
                uu={"bias":bp,"dbias":bp-I["b2"],"Cb3":C.T@W["b3"],
                    "C0db3":I["W3"].T@(W["b3"]-I["b3"]),
                    "dCdb3":(C-I["W3"]).T@(W["b3"]-I["b3"])}[uname]
                pred=P.T@uu
                beta=np.cov(pred,ff,bias=True)[0,1]/(np.var(pred)+1e-12)
                residual=ff-ff.mean()-beta*(pred-pred.mean())
                correction=shrink*uu[j]*residual/(beta*np.sum(uu[m]**2)+1e-12)
                Pout.append(P[j]+correction)
            Pout=np.array(Pout);E=Pout-B[act]
            sc=(np.sum(E**2)/np.sum(B[act]**2),np.sum((E@F)**2)/np.sum((B[act]@F)**2))
            results.append((*sc,uname,fname,shrink));preds.append(Pout);cfgs.append((uname,fname,shrink))
print("best raw",sorted(results)[:12])
print("best products",sorted(results,key=lambda x:x[1])[:12])
np.savez("/work/biasflow_cv.npz",preds=np.array(preds),scores=np.array([r[:2] for r in results]),
         configs=np.array(cfgs,dtype=str),act=act)
