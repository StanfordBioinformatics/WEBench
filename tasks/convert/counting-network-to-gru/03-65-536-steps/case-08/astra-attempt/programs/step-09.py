# WHY: MILP bounds certify counter gates over all valid discrete states and ticks.
# This is global activation-region analysis, not sequence execution or fitting.
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint

p=np.load('/work/answer.npz')
d=np.load('/work/design_indices.npz')
H=41
reports=[]

def certify(modulus,bits,tick_units,carry,term=None):
    bits=list(map(int,bits))
    k=len(bits)
    # Variables: old bits, tick, new bits, overflow, optional old-terminal predicate.
    tick=k
    new0=k+1
    overflow=2*k+1
    terminal=2*k+2 if term is not None else None
    n=2*k+2+(term is not None)
    rows=[]; lows=[]; highs=[]
    def add(v,lo,hi):
        rows.append(np.asarray(v,float)); lows.append(lo); highs.append(hi)
    oldnum=np.zeros(n); oldnum[:k]=2.0**np.arange(k)
    newnum=np.zeros(n); newnum[new0:new0+k]=2.0**np.arange(k)
    add(oldnum,0,modulus-1)
    add(newnum,0,modulus-1)
    relation=newnum-oldnum
    relation[tick]=-1
    relation[overflow]=modulus
    add(relation,0,0)
    if terminal is not None:
        v=oldnum.copy(); v[terminal]=-(modulus-1)
        add(v,0,np.inf)
        v=oldnum.copy(); v[terminal]=-1
        add(v,-np.inf,modulus-2)

    def affine(row):
        f=np.zeros(n)
        f[:k]=p['W_hh'][row,bits]
        tw=p['W_hh'][row,list(tick_units)]
        assert np.all(tw==tw[0])
        f[tick]=tw[0]
        if terminal is not None:
            f[terminal]=p['W_hh'][row,term]
        used=bits+list(tick_units)+([] if term is None else [term])
        other=p['W_hh'][row].copy(); other[used]=0
        assert not np.any(other)
        assert not np.any(p['W_ih'][row])
        return f,float(p['b_ih'][row]+p['b_hh'][row])

    def optimize(f,extra,maximize=False):
        rr=list(rows); ll=list(lows); uu=list(highs)
        for v,lo,hi in extra:
            rr.append(v); ll.append(lo); uu.append(hi)
        result=milp((-f if maximize else f),integrality=np.ones(n),
                    bounds=Bounds(np.zeros(n),np.ones(n)),
                    constraints=LinearConstraint(np.array(rr),ll,uu),
                    options={"mip_rel_gap":0.0})
        assert result.success, result.message
        return float(f@result.x)

    for j,u in enumerate(bits):
        f,b=affine(H+u)
        same=np.zeros(n); same[j]=-1; same[new0+j]=1
        flip=np.zeros(n); flip[j]=1; flip[new0+j]=1
        hold_min=optimize(f,[(same,0,0)])+b
        flip_max=optimize(f,[(flip,1,1)],True)+b
        reports.append((modulus,f'bit{j}',hold_min,-flip_max))
        assert hold_min>=39.999 and flip_max<=-39.999

    f,b=affine(carry)
    v=np.zeros(n); v[overflow]=1
    on_min=optimize(f,[(v,1,1)])+b
    off_max=optimize(f,[(v,0,0)],True)+b
    reports.append((modulus,'carry',on_min,-off_max))
    assert on_min>=39.999 and off_max<=-39.999

    if terminal is not None:
        f,b=affine(term)
        v=np.zeros(n); v[tick]=1
        on_min=optimize(f,[(v,1,1),(newnum,modulus-1,modulus-1)])+b
        off_max=optimize(f,[(v,1,1),(newnum,0,modulus-2)],True)+b
        reports.append((modulus,'terminal candidate',on_min,-off_max))
        assert on_min>=39.999 and off_max<=-39.999
        f,b=affine(H+term)
        hold_min=optimize(f,[(v,0,0)])+b
        load_max=optimize(f,[(v,1,1)],True)+b
        reports.append((modulus,'terminal update',hold_min,-load_max))
        assert hold_min>=39.999 and load_max<=-39.999

certify(24,d['bits24'],d['B'],19)
certify(250,d['bits250'],[19],29,28)
for row in reports:
    print(row)
np.save('/work/counter_certificates.npy',np.array(reports,dtype=str))
print("All counter predicate margins certified >= 40.")
