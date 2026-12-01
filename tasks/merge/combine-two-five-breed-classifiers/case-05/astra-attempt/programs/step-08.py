# WHY: Refine merged kernel directions with constrained, weight-only dictionary factorization.
from pathlib import Path
p=Path("/work/merge_weights.py")
s=p.read_text()
s=s.replace("spherical=True,refine=True,soft=0):",
            "spherical=True,refine=True,soft=0,dictionary_steps=0):")
old='''            U=norm[:,None]*((1-soft)*(U>0)+soft*fold)
        nxt=LAYERS[LAYERS.index(l)+1]'''
new='''            if dictionary_steps:
                # The original normalized kernels are the only reconstruction targets.
                original_w=w/norm.reshape((-1,)+(1,)*(w.ndim-1))
                original_b=b/norm
                q=(norm*downstream_importance(net,l))**2
                q/=q.mean()
                weight_matrix=original_w.reshape(len(w),-1)
                anchor_w=net[l+"_W"].reshape(k,-1).copy()
                anchor_b=net[l+"_b"].copy()
                def objective(cf, cc):
                    return float(np.sum(q[:,None]*(z-cf@cc)**2))
                initial=objective(fold,cent)
                history=[initial]
                for iteration in range(dictionary_steps):
                    gram=fold.T@(q[:,None]*fold)
                    ridge=.02*np.maximum(np.diag(gram),.01)
                    H=gram+np.diag(ridge)
                    rhs=fold.T@(q[:,None]*weight_matrix)+ridge[:,None]*anchor_w
                    optw=np.linalg.solve(H,rhs).reshape(net[l+"_W"].shape)
                    optb=np.linalg.solve(H,fold.T@(q*original_b)+ridge*anchor_b)
                    best=(objective(fold,cent),None,None,None)
                    for step in [1.,.5,.25,.125,.0625]:
                        cw=(1-step)*net[l+"_W"]+step*optw
                        cb=(1-step)*net[l+"_b"]+step*optb
                        cc=metric(cw,cb,ell,color if l=="c1" else 1.)
                        cn=np.maximum(np.linalg.norm(cc,axis=1),1e-12)
                        cw=cw/cn.reshape((-1,)+(1,)*(cw.ndim-1))
                        cb=cb/cn; cc=cc/cn[:,None]
                        value=objective(fold,cc)
                        if value<best[0]: best=(value,cw,cb,cc)
                    if best[1] is None: break
                    net[l+"_W"],net[l+"_b"],cent=best[1:]
                    fold=simplex_fold(z,cent,np.argmax(fold,axis=1),neighbors=5)
                    history.append(objective(fold,cent))
                    if len(history)>2 and history[-2]-history[-1]<1e-7: break
                print("dictionary",l,"weighted kernel error",history[0],"=>",history[-1],
                      "iterations",len(history)-1)
            U=norm[:,None]*((1-soft)*(U>0)+soft*fold)
        nxt=LAYERS[LAYERS.index(l)+1]'''
assert old in s
s=s.replace(old,new)
p.write_text(s)
exec(s)
import json
r=build("/work/merge_dictionary.npz",(1.25,1.,.75),2.,2.,soft=1.,dictionary_steps=20)
print(json.dumps(r))
