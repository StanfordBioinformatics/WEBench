# WHY: Inspect initialization-aware weight anchors and residual Gram relations to guide a weight-only reconstruction.
import numpy as np
z=np.load("/work/weights.npz");i=np.load("/work/initialization.npz")
mv=np.load("/work/modular_validation.npz");den=np.load("/work/denoised_C.npz")
A=z["W1"];a=z["b1"];B=z["W2"];b=z["b2"];C=z["W3"];c=z["b3"];D=z["W4"];d=z["b4"]
A0=i["W1"];a0=i["b1"];B0=i["W2"];b0=i["b2"];C0=i["W3"];c0=i["b3"];D0=i["W4"];d0=i["b4"]
good=mv["good"];Q=mv["QA"]
CD=C-C0;ad=a-a0;cd=c-c0
fn=[];FF=[]
for nm,v in [("Cnorm2",np.sum(C*C,0)),("CDnorm2",np.sum(CD*CD,0)),
             ("C0CD",np.sum(C0*CD,0)),("b2init",b0)]:
    fn.append(nm);FF.append(v)
for cn,CC in [("C",C),("C0",C0),("CD",CD),("tanhC",np.tanh(C/.1)),("tanhCD",np.tanh(CD/.1))]:
    for bn,bb in [("c",c),("c0",c0),("cd",cd),("Db",D.T@d),("Dbd",D.T@(d-d0)),
                  ("Dnegmean",np.minimum(D,0).mean(0)),("one",np.ones(320))]:
        fn.append(cn+"_"+bn);FF.append(CC.T@bb)
FF=np.array(FF).T
targets=np.c_[b,b-b0,B@a,B@ad,B.mean(1),B@np.linalg.norm(A,axis=1)]
tn=["b2","delta_b2","B_b1","B_delta_b1","B_mean","B_A_norm"]
for k,n in enumerate(tn):
    rr=[]
    for p,nam in enumerate(fn):
        co=np.corrcoef(FF[good,p],targets[good,k])[0,1]
        rr.append((abs(co),co,nam))
    print(n,sorted(rr,reverse=True)[:8])
# Compare row Gram signals after subtracting the recovered initialization component.
BB=B-2*np.linalg.norm(A,axis=1)[None,:]*B0
pair=np.triu_indices(len(good),1)
for residual,name in [(BB,"init residual"),(BB-(BB@Q)@Q.T,"init and summary residual")]:
    target=(residual[good]@residual[good].T)[pair]
    results=[]
    for nm,CC in [("C",C),("CD",CD),("tanhC",np.tanh(C/.1)),("tanhCD",np.tanh(CD/.1)),
                  ("Cminus05C0",C-.5*C0),("Cminus15C0",C-1.5*C0),
                  ("old_denoised",den["c2_tanh1"])]:
        CC=CC-CC.mean(0)
        G=CC.T@CC
        co=np.corrcoef(G[np.ix_(good,good)][pair],target)[0,1]
        results.append((co,nm))
    print(name,sorted(results,reverse=True))
np.savez("/work/init_aware_features.npz",features=FF,names=np.array(fn),good=good)
