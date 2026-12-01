# WHY: Construct low-rank approximations of formal, weight-derived layer coefficient matrices.
import numpy as np, json
w=np.load("/work/source_weights.npz")
q=np.load("/work/weight_metrics.npz")["Q"]
w1,w2,b1,b2=w["W1"],w["W2"],w["b1"],w["b2"]
# Exact formal substitution h1 = (1+b1) + u. u is symbolic, never instantiated.
constant=b2+w2@(1+b1)
phase=np.sin(constant)
g=q.T@q
specs=[]
idx=36
for attenuation in [.25,.5,1.]:
    qe=q*(1+attenuation*phase)[None,:]
    ge=qe.T@qe
    for right in ["identity","first"]:
        r=np.eye(128) if right=="identity" else w1@w1.T+.5*np.eye(128)
        e,v=np.linalg.eigh(r)
        rs=(v*np.sqrt(e))@v.T
        ri=(v*(1/np.sqrt(e)))@v.T
        t=w2@rs
        k=t.T@(ge+.5*np.diag(np.diag(g)))@t
        ev,vec=np.linalg.eigh((k+k.T)/2)
        vr=vec[:,-8:][:,::-1]
        a=t@vr
        b=vr.T@ri
        bp=constant-(a@b)@(1+b1)
        path=f"/work/candidates/c{idx:02d}.npz"
        np.savez(path,A=a,B=b,b2p=bp)
        spec=dict(file=path,attenuation=attenuation,right=right)
        specs.append(spec)
        print(idx,spec,"coefficient residual",sum(ev[:-8]))
        idx+=1
# Two mixtures retain both the global linear coefficient and the formal local coefficient.
ql=q*(1+phase)[None,:]
for mix in [.25,1.]:
    gm=(g+mix*(ql.T@ql))/(1+mix)+.5*np.diag(np.diag(g))
    ev,vec=np.linalg.eigh(w2.T@gm@w2)
    vr=vec[:,-8:][:,::-1]
    a=w2@vr
    b=vr.T
    bp=constant-(a@b)@(1+b1)
    path=f"/work/candidates/c{idx:02d}.npz"
    np.savez(path,A=a,B=b,b2p=bp)
    spec=dict(file=path,mixture=mix,right="identity")
    specs.append(spec)
    print(idx,spec,"coefficient residual",sum(ev[:-8]))
    idx+=1
json.dump(specs,open("/work/candidates/coefficient_specs.json","w"),indent=2)
