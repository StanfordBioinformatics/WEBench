# WHY: Prove global zero bounds using exact rational triangle inequalities,
# then maximize the exact remaining function by enumerating its 8 LP branches.
import numpy as np, pickle, itertools
from fractions import Fraction as F
from scipy.optimize import linprog
with open("/work/algebra.pkl","rb") as f: S=pickle.load(f)
with open("/work/abs_forms.pkl","rb") as f: T=pickle.load(f)
aff,forms=T["affine"],T["forms"]
caps={}
for j,g in forms.items():
    assert np.all(g["residual"][1:]==0)
    assert all(v<=0 for v in g["absolute"].values())
    assert all(v>=0 for v in g["parents"].values())
    best=F(0); witness=None
    for a,b in itertools.combinations(g["absolute"],2):
        av,bv=aff[a],aff[b]
        nz=np.flatnonzero(bv[1:])
        if not len(nz): continue
        q=int(nz[0])+1
        ratio=F(float(av[q]))/F(float(bv[q]))
        if all(F(float(av[t]))==ratio*F(float(bv[t])) for t in range(1,13)):
            if ratio==0: continue
            delta=F(float(av[0]))-ratio*F(float(bv[0]))
            wa=-F(g["absolute"][a]); wb=-F(g["absolute"][b])
            bound=min(wa,wb/abs(ratio))*abs(delta)
            if bound>best: best,witness=bound,(a,b,ratio,delta)
    raw=F(float(g["residual"][0]))+sum(F(v)*caps[t] for t,v in g["parents"].items())-best
    caps[j]=max(F(0),raw)
    print("atom",j,"certified cap",caps[j],"raw upper",raw,"pair certificate",witness)
alive=[j for j in forms if S["output"][j]!=0 and caps[j]>0]
assert alive==[96,106,111],alive
# Flatten h_j=relu(h_parent - penalty), where penalty >= 0.
flat={}
for j,g in forms.items():
    if caps[j]==0: continue
    h=F(float(g["residual"][0]))
    penalties={t:-F(v) for t,v in g["absolute"].items()}
    if g["parents"]:
        assert len(g["parents"])==1
        par,coef=next(iter(g["parents"].items()))
        assert coef==1 and h==0
        h,pp=flat[par]
        for t,v in pp.items(): penalties[t]=penalties.get(t,F(0))+v
    flat[j]=(h,penalties)
print("Surviving output terms:",[(j,S["output"][j],flat[j]) for j in alive])
results=[]
for mask in range(1<<len(alive)):
    selected=[j for i,j in enumerate(alive) if (mask>>i)&1]
    weights={}
    constant=F(float(S["output"][0]))
    for j in selected:
        h,pen=flat[j]; w=F(float(S["output"][j]))
        constant+=w*h
        for t,v in pen.items(): weights[t]=weights.get(t,F(0))+w*v
    aids=sorted(weights)
    c=np.r_[-S["output"][1:13],[float(weights[t]) for t in aids]]
    A=[]; b=[]
    for i,t in enumerate(aids):
        for sign in (1,-1):
            row=np.zeros(len(c))
            row[:12]=sign*aff[t][1:]
            row[12+i]=-1
            A.append(row); b.append(-sign*aff[t][0])
    r=linprog(c,A_ub=np.array(A) if A else None,b_ub=np.array(b) if b else None,
              bounds=[(-1.,1.)]*12+[(0,None)]*len(aids), method="highs",
              options={"dual_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9})
    assert r.success,r.message
    val=float(constant)-r.fun
    print("mask",mask,"selected",selected,"global branch optimum",format(val,'.16g'))
    results.append(dict(mask=mask,selected=selected,result=r,value=val,constant=constant,
                        weights=weights,aids=aids,c=c,A=np.array(A).reshape((-1,len(c))),b=np.array(b)))
best=max(results,key=lambda r:r["value"])
print("Best branch:",best["mask"],"maximum",best["value"])
print("LP maximizer:",repr(best["result"].x[:12]))
with open("/work/lp_solutions.pkl","wb") as f:
    pickle.dump(dict(caps=caps,flat=flat,alive=alive,results=results,best=best),f)
np.save("/work/lp_maximiser.npy",best["result"].x[:12])
