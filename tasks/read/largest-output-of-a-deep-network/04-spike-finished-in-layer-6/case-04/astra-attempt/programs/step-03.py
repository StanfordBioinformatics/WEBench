# WHY: Obtain globally valid LP bounds and simplify only ReLUs whose signs are certified over the box.
import numpy as np, pickle, math, time
from fractions import Fraction as F
from scipy.optimize import linprog

D=pickle.load(open("/work/symbolic.pkl","rb"))
orig=D["nodes"]; needed=sorted(D["needed"])
N=12+len(needed)
A=[]; B=[]; vb=[(F(-1),F(1)) for _ in range(12)]
mapping={i:{i:F(1)} for i in range(12)}
newnodes={}; sourceids={}; certificates=[]
def addto(out,e,s=F(1)):
    for j,a in e.items():
        z=out.get(j,F(0))+s*a
        if z: out[j]=z
        elif j in out: del out[j]
def rewrite(e):
    out={}
    for j,a in e.items():
        if j==-1: addto(out,{-1:a})
        else: addto(out,mapping[j],a)
    return out
def pow2scale(v):
    if v<=0:return F(1)
    ex=math.ceil(math.log2(float(v)))
    return F(2)**ex
def arr(e):
    z=np.zeros(len(vb))
    for j,a in e.items():
        if j>=0:z[j]=float(a)
    return z
def exact_lower(c,res,reconstruct=False):
    dual=[F(float(v)) if not reconstruct else F(float(v)).limit_denominator(1048576)
          for v in res.ineqlin.marginals]
    dual=[min(F(0),d) for d in dual]
    residual={j:a for j,a in c.items() if j>=0}
    val=c.get(-1,F(0))
    for d,row,b in zip(dual,A,B):
        if d:
            val+=d*b
            addto(residual,row,-d)
    for j,a in residual.items():
        val+=a*(vb[j][0] if a>0 else vb[j][1])
    return val
def lower_bound(e):
    mat=np.zeros((len(A),len(vb)))
    for ii,row in enumerate(A):
        for jj,a in row.items():mat[ii,jj]=float(a)
    res=linprog(arr(e), A_ub=mat if len(A) else None,
                b_ub=np.array([float(v) for v in B]) if B else None,
                bounds=[(float(l),float(u)) for l,u in vb],method="highs",
                options={"dual_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9})
    if not res.success: raise RuntimeError(res.message)
    b1=exact_lower(e,res)
    if abs(float(b1))<1e-5:
        b1=max(b1,exact_lower(e,res,True))
    return b1, float(res.fun)+float(e.get(-1,0))
def outward(v,lower=True):
    q=2**36
    return F(math.floor(v*q) if lower else math.ceil(v*q),q)

start=time.time()
for old in needed:
    e=rewrite(orig[old])
    scale=pow2scale(max([abs(v) for v in e.values()]+[F(1)]))
    en={j:a/scale for j,a in e.items()}
    l,lpmin=lower_bound(en)
    ne={j:-a for j,a in en.items()}
    nl,negmax=lower_bound(ne)
    u=-nl
    if l>=0:
        mapping[old]=e
        status="active"
    elif u<=0:
        mapping[old]={}
        status="zero"
    else:
        l=outward(l,True);u=outward(u,False)
        j=len(vb)
        vb.append((F(0),u))
        mapping[old]={j:scale}
        newnodes[j]=en;sourceids[j]=old
        # en - r <= 0
        row={i:a for i,a in en.items() if i>=0}
        row[j]=row.get(j,F(0))-1
        A.append(row);B.append(-en.get(-1,F(0)))
        # (u-l)r - u*en <= -u*l, scaled by a power of two.
        sc=pow2scale(max(u-l,u,F(1)))
        row={i:-u*a/sc for i,a in en.items() if i>=0}
        row[j]=row.get(j,F(0))+(u-l)/sc
        A.append(row);B.append(u*(en.get(-1,F(0))-l)/sc)
        status=f"unstable q{j}"
    certificates.append((old,l,u,status))
    print(f"r{old}: [{float(l*scale):.8g}, {float(u*scale):.8g}] {status}")
output=rewrite(D["output"])
relevant=set()
def visit(e):
    for j in e:
        if j>=12 and j not in relevant:
            relevant.add(j);visit(newnodes[j])
visit(output)
print("Remaining nodes:",len(newnodes),"relevant:",len(relevant))
print("Output:",{j:float(a) for j,a in sorted(output.items())})
print("Elapsed:",time.time()-start)
pickle.dump(dict(nodes=newnodes,output=output,bounds=vb,A=A,B=B,
                 relevant=relevant,sourceids=sourceids,certificates=certificates),
            open("/work/lp_reduced.pkl","wb"))
