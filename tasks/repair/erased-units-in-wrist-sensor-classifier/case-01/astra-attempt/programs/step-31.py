# WHY: Build coupled parameter-update predictors and validate them against withheld incoming-weight rows.
import numpy as np
I=np.load("/work/initialization.npz")
A=W["W1"];B=W["W2"];C=W["W3"];D=W["W4"]
A0=I["W1"];B0=I["W2"];C0=I["W3"];da=A-A0;dc=C-C0
L=W["lost_units"].astype(int);K=np.setdiff1d(np.arange(16),L);act=K[np.linalg.norm(B[K],axis=1)>1]
old=np.load("/work/init_trace_features.npz")
feats=[old["X"][:,:,i] for i in range(old["X"].shape[2])];names=list(old["names"]);groups=list(old["groups"])
def add(n,x,g):
    x=np.broadcast_to(x,(16,320)).copy();scale=np.sqrt(np.mean(x[act]**2))
    if scale>1e-12:feats.append(x/scale);names.append(n);groups.append(g)
aa=np.c_[A,W["b1"]];a0=np.c_[A0,I["b1"]];dd=aa-a0
Gs={}
for n,g in [("AA",aa@aa.T),("A0A",a0@aa.T),("AA0",aa@a0.T),("dAdA",dd@dd.T),
            ("signDA",np.tanh(dd/.03)@np.tanh(dd/.03).T)]:
    g=g-np.diag(np.diag(g));g/=np.linalg.norm(g)/320
    Gs[n]=g
up=np.load("/work/refined_upstream_kernels.npz")
g=up["G"][0];Gs["kernel"]=g/np.linalg.norm(g)*320
for gn,g in Gs.items():add("B0_"+gn+"_new",B0@g,"newup")
Hs={}
for n,h in [("C0dC",C0.T@dc),("dCC0",dc.T@C0),("dCdC",dc.T@dc),
            ("signDC",np.tanh(dc/.04).T@np.tanh(dc/.04))]:
    h=h-np.diag(np.diag(h));h/=np.linalg.norm(h)/16;Hs[n]=h
    add(n+"_B0_new",h@B0,"newdown")
for hn,h in Hs.items():
    for gn,g in Gs.items():add(hn+"_B0_"+gn,h@B0@g,"coupled")
# Linearized two-layer update identities, from both sides of W2.
for frac in [0,.5,1]:
    am=a0+frac*dd
    bb=B0
    inferred=np.linalg.solve(bb@bb.T+.01*np.eye(16),bb@dd)
    add("up_inverse_"+str(frac),inferred@am.T,"inverse")
    z=am.T@bb.T
    add("down_inverse_"+str(frac),C0.T@dc@np.linalg.pinv(z)@am.T,"inverse")
# Local nonlinear amplification descriptors.
ga=np.sum(A*A0,axis=1)/np.sum(A0*A0,axis=1)
na=np.linalg.norm(A,axis=1);nd=np.linalg.norm(da,axis=1)
gc=np.sum(C*C0,axis=0)/np.sum(C0*C0,axis=0)
nc=np.linalg.norm(dc,axis=0)
for un,u in [("gain2",ga**2),("norm2",na**2),("dAnorm2",nd**2),("bias2",W["b1"]**2)]:
    u=(u-u.mean())/u.std()
    add("B0*"+un,B0*u,"nonlinear")
    for vn,vv in [("gainC",gc),("dCnorm",nc)]:
        vv=(vv-vv.mean())/vv.std()
        add(vn+"B0"+un,vv[:,None]*B0*u,"nonlinear")
X=np.stack(feats,axis=2)
np.savez("/work/extended_trace_features.npz",X=X,names=np.array(names),groups=np.array(groups))
print("features",X.shape)
F=np.load("/work/repair_features.npz")["F"];F=F/np.linalg.norm(F,axis=0)
S=np.load("/work/upstream_smoother.npz")["S"]
hk=np.load("/work/downstream_kernels.npz")
hi=np.flatnonzero(hk["names"]=="('dD', 40, 'adapt_half', 0)")[0];H=hk["H"][hi]
core=["base","gains","upgram","downgram"]
sets={"gain2":core+["gains2"],"coupled":core+["coupled","newup","newdown"],
      "inverse":core+["inverse"],"nonlinear":core+["gains2","nonlinear"],
      "alltrace":core+["gains2","coupled","newup","newdown","inverse","nonlinear"],
      "all":list(set(groups))}
results=[];preds=[];cfgs=[]
for sn,gs in sets.items():
    sel=np.isin(groups,gs);xx=X[:,:,sel];p=sel.sum()
    for reg in [10,100,300,1000,3000,10000]:
        for cond in [False,True]:
            P=[]
            for j in act:
                k=act[act!=j];xt=xx[k].reshape(-1,p)
                co=np.linalg.solve(xt.T@xt+reg*np.eye(p),xt.T@B[k].ravel())
                pp=np.einsum("kif,f->ki",xx,co);pj=pp[j]
                if cond:
                    cc=np.linalg.solve(H[np.ix_(k,k)]+.03*np.eye(len(k)),H[k,j])
                    pj=pj+cc@(B[k]-pp[k])@S
                P.append(pj)
            P=np.array(P);E=P-B[act]
            sc=(np.sum(E*E)/np.sum(B[act]**2),np.sum((E@F)**2)/np.sum((B[act]@F)**2))
            results.append((*sc,sn,reg,cond));preds.append(P);cfgs.append((sn,reg,cond))
print("best raw",sorted(results)[:14])
print("best products",sorted(results,key=lambda x:x[1])[:14])
np.savez("/work/extended_trace_cv.npz",preds=np.array(preds),scores=np.array([r[:2] for r in results]),
         configs=np.array(cfgs,dtype=str),act=act)
