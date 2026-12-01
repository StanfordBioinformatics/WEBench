# WHY: Solve eight global LPs equivalent to maximizing the algebraically reduced network.
import numpy as np, pickle, itertools
from fractions import Fraction as F
from scipy.optimize import linprog
D=pickle.load(open("/work/reduced.pkl","rb")); defs=D["defs"]; zeros=D["zeros"]
def add(a,b,s=F(1)):
    r=a.copy()
    for j,v in b.items():
        r[j]=r.get(j,F(0))+s*v
        if not r[j]: del r[j]
    return r
def absform(e):
    lin={j:v for j,v in e.items() if j not in zeros}; ab={}
    for j,v in list(lin.items()):
        if j>=12 and all(k<12 for k in defs[j]):
            del lin[j]; lin=add(lin,defs[j],v/2); ab[j]=v/2
    return lin,ab
cache={}
def flatten(q):
    if q in cache:return cache[q]
    lin,ab=absform(defs[q]); pens={j:-v for j,v in ab.items()}
    assert all(v>=0 for v in pens.values())
    parents=[j for j in lin if j>=12]
    assert all(j==-1 or j>=12 for j in lin)
    if not parents:
        eps=lin.get(-1,F(0))
    else:
        assert len(parents)==1 and lin[parents[0]]==1 and -1 not in lin
        eps,p=flatten(parents[0]); pens=add(pens,p)
    cache[q]=(eps,pens)
    return cache[q]
out=D["reduced_out"]
tents=sorted(j for j in out if j>=12)
for q in tents: print("tent",q,"coefficient",out[q],"flattened",flatten(q))
base=np.array([float(out.get(j,0)) for j in range(12)])
records=[]
for mask in range(1<<len(tents)):
    selected=[q for i,q in enumerate(tents) if mask>>i&1]
    const=out.get(-1,F(0)); penalties={}
    for q in selected:
        eps,p=flatten(q)
        const+=out[q]*eps;penalties=add(penalties,p,out[q])
    forms=sorted(penalties); n=12+len(forms)
    c=np.r_[-base,[float(penalties[j]) for j in forms]]
    A=[];b=[]
    for t,j in enumerate(forms):
        v=np.array([float(defs[j].get(i,0)) for i in range(12)])
        offset=float(defs[j].get(-1,0))
        for sign in [1,-1]:
            row=np.zeros(n); row[:12]=sign*v;row[12+t]=-1
            A.append(row);b.append(-sign*offset)
    res=linprog(c,A_ub=np.array(A) if A else None,b_ub=np.array(b) if b else None,
                bounds=[(-1,1)]*12+[(0,None)]*len(forms),method="highs",
                options={"dual_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9})
    assert res.success,res.message
    value=float(const)-res.fun
    record=dict(mask=mask,selected=selected,value=value,x=res.x[:12],solution=res.x,
                forms=forms,penalties=penalties,constant=const,result=res)
    records.append(record)
    print("subset",selected,"global LP optimum",format(value,'.15g'),"x",res.x[:12])
best=max(records,key=lambda r:r["value"])
print("BEST",best["selected"],format(best["value"],".17g"))
np.savez("/work/lp_answer.npz",maximiser=best["x"].astype(np.float64),
         maximum=np.array([best["value"]],dtype=np.float64))
pickle.dump(dict(records=records,best=best,tents=tents,flattened=cache),
            open("/work/tent_optima.pkl","wb"))
