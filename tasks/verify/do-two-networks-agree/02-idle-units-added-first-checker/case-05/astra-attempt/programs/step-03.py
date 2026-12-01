# WHY: Audit the saved certificate with exact rational affine algebra, not network evaluation.
import numpy as np
from fractions import Fraction as F

W = dict(np.load("/work/weights.npz"))
C = dict(np.load("/work/answer.npz"))
def rational(v):
    return F.from_float(float(v))
def add_scaled(dst, src, scale):
    if not scale:
        return
    for j,v in src.items():
        q = dst.get(j,F(0)) + scale*v
        if q:
            dst[j] = q
        else:
            dst.pop(j,None)
def affine(row, bias, prev):
    result = {}
    if bias:
        result[0] = rational(bias)
    for w,e in zip(row,prev):
        if w:
            add_scaled(result,e,rational(w))
    return result
# Index 0 denotes the constant; 1..16 are input variables.
bounds = {0:(F(1),F(1))}
bounds.update({j:(F(-1),F(1)) for j in range(1,17)})
def interval(e):
    lo,hi=F(0),F(0)
    for j,v in e.items():
        l,u=bounds[j]
        if v >= 0:
            lo+=v*l; hi+=v*u
        else:
            lo+=v*u; hi+=v*l
    return lo,hi

prev={n:[{j:F(1)} for j in range(1,17)] for n in ("A","B")}
total_matches=0
for l in range(1,4):
    refs={}
    current={}
    counts={0:0,1:0,2:0}
    zero_margins=[]
    active_margins=[]
    for n in ("A","B"):
        p=n.lower()
        current[n]=[]
        for i,(row,bias) in enumerate(zip(W[f"{n}_W{l}"],W[f"{n}_b{l}"])):
            pre=affine(row,bias,prev[n])
            kind=int(C[p+"_kind"][l-1,i])
            counts[kind]+=1
            lo,hi=interval(pre)
            if kind==0:
                assert hi <= 0, (l,n,i,"inactive",hi)
                zero_margins.append(-hi)
                out={}
            elif kind==1:
                assert lo >= 0, (l,n,i,"active",lo)
                active_margins.append(lo)
                out=pre
            else:
                k=int(C[p+"_group"][l-1,i])
                s=rational(C[p+"_scale"][l-1,i])
                assert s > 0
                ref={j:v/s for j,v in pre.items()}
                var=17+(l-1)*512+k
                if k not in refs:
                    refs[k]=ref
                    _,u=interval(ref)
                    bounds[var]=(F(0),max(F(0),u))
                else:
                    assert ref==refs[k],(l,n,i,"nonidentical group",k)
                    total_matches+=1
                out={var:s}
            current[n].append(out)
    print("Exact layer",l,"passed; kinds",counts,"groups",len(refs),
          "minimum inactive margin",float(min(zero_margins)),
          "minimum active margin",float(min(active_margins)))
    prev=current

ys={n:affine(W[n+"_W4"][0],W[n+"_b4"][0],prev[n]) for n in ("A","B")}
assert ys["A"]==ys["B"], "Outputs are not exactly identical"
print("Exact proportional-group matches verified:",total_matches)
print("Exact output equality verified;",len(ys["A"]),"nonzero affine terms.")
print("Saved keys:",sorted(C))
open("/work/exact_audit.txt","w").write(
    "All sign bounds, all group identities, and output equality verified with exact Fractions.\n")
