# WHY: Certify structural invariants from weights and bound counter-gate margins over whole Boolean-domain relaxations; this does not execute a network.
import numpy as np, json
from scipy.optimize import linprog
D=np.load("/work/normalized.npz")
G=np.load("/work/answer.npz")
M=json.load(open("/work/design.json"))
A,U,b=D["W"],D["U"],D["b"]
auto=D["auto"].astype(int)
H=50
Wh=G["W_hh"]; bias=G["b_ih"]+G["b_hh"]

# The automaton incoming-state sets partition its 20 edges.
groups={}
for src in auto:
    assert b[src]+A[src,37]==-1
    assert U[src,2]==0
    assert set(A[src,auto]).issubset({0.,1.})
    key=tuple(np.flatnonzero(A[src,auto]))
    groups.setdefault(key,[]).append(int(src))
assert len(groups)==5
members=[j for key in groups for j in key]
assert sorted(members)==list(range(20))
patterns={(-.5,-.5),(-.5,.5),(.5,-.5),(.5,.5)}
for incoming,rows in groups.items():
    assert len(rows)==4
    assert {tuple(U[i,:2]) for i in rows}==patterns
initial=[i for i in auto if b[i]==0]
assert len(initial)==4
assert len({tuple(A[i,auto]) for i in initial})==1
assert all(A[i,37]==-1 for i in initial)
assert all(b[i]==-1 and A[i,37]==0 for i in auto if i not in initial)
assert np.array_equal(A[6],A[12]) and b[6]==-45 and b[12]==0
assert np.array_equal(A[33],A[7]) and b[33]==-195 and b[7]==0
print("Automaton partition, initialization, and counter-equation checks passed.")

def extreme(a,c,eq=(),ub=(),maximize=False):
    n=len(a)
    E=np.array([p[0] for p in eq]) if eq else None
    f=np.array([p[1] for p in eq]) if eq else None
    B=np.array([p[0] for p in ub]) if ub else None
    d=np.array([p[1] for p in ub]) if ub else None
    r=linprog(-a if maximize else a,A_ub=B,b_ub=d,A_eq=E,b_eq=f,
              bounds=[(0.,1.)]*n,method="highs")
    assert r.success
    return float((-r.fun if maximize else r.fun)+c)

margins=[]
for key in ["counter1","counter2"]:
    C=M[key]; indices=C["bits"]; n=len(indices); offset=C["offset"]
    ob=np.array([(offset>>j)&1 for j in range(n)])
    inc=np.zeros(H)
    if key=="counter1":
        for src,i in M["automaton"].items(): inc[i]=A[6,int(src)]
    else: inc[M["counter1"]["carry"]]=1
    support=np.flatnonzero(inc)
    def gate_form(row):
        alpha=Wh[row,support[0]]
        external=Wh[row].copy(); external[indices]=0
        assert np.array_equal(external,alpha*inc)
        assert np.all(G["W_ih"][row]==0)
        return np.r_[alpha,Wh[row,indices]*(1-2*ob)], float(bias[row]+Wh[row,indices]@ob)
    I=np.zeros(n+1); I[0]=1
    allbits=np.r_[0.,np.ones(n)]
    for j,idx in enumerate(indices):
        a,c=gate_form(H+idx)
        lower=np.zeros(n+1); lower[1:1+j]=1
        upper=allbits-lower
        eq=[(I,1.),(lower,float(j))]
        ub=[(upper,float(n-j-1))] if ob[j] else []
        true_max=extreme(a,c,eq=eq,ub=ub,maximize=True)
        false_mins=[extreme(a,c,eq=[(I,0.)])]
        if j: false_mins.append(extreme(a,c,ub=[(lower,float(j-1))]))
        if ob[j]: false_mins.append(extreme(a,c,eq=[(allbits,float(n))]))
        false_min=min(false_mins)
        assert true_max<=-64.+1e-8 and false_min>=64.-1e-8
        margins.extend([-true_max,false_min])
    a,c=gate_form(C["carry"])
    true_min=extreme(a,c,eq=[(I,1.),(allbits,float(n))])
    false_max=max(extreme(a,c,eq=[(I,0.)],maximize=True),
                  extreme(a,c,ub=[(allbits,float(n-1))],maximize=True))
    assert true_min>=64.-1e-8 and false_max<=-64.+1e-8
    margins.extend([true_min,-false_max])
    print(key,": all bit-flip and carry gates certified.")
print("Smallest certified gate-preactivation magnitude:",min(margins))

proof = """
The automaton has five disjoint incoming-edge sets, each with four outgoing
sign patterns. Its Boolean preactivations are 1 for exactly one edge and
nonpositive for all other edges. Initialization is the distinguished
default group. GRU reset thresholds at 1/2 reproduce these edge indicators.

For either source counter, C'=R+inc, p'=max(C'-(m-1),0),
R'=C'-m*p', with R in {0,...,m-1}. Thus it is a modulo-m counter.
Encode N=2^n-m+R in binary, complementing the offset's one bits so h0=0.
Ordinary increment flips bit j iff inc=1 and all lower bits are 1.
For offset-one bits only, suppress that flip at all-ones overflow.
Overflow then maps exactly to the offset, and a separate carry bit marks it.
The linear gate inequalities were bounded over the full Boolean-domain
relaxations. Their magnitude is at least 64, giving exact saturated gates
under the stated float64 tanh sigmoid. Candidate values are tanh(64),
tanh(0), or tanh(64-64*h), hence exact Boolean values.

For a source hold, combine its gated value g and accumulator a as H=a+g.
The equations give H'=(1-p)*H+p*v for 0<=H,v<=1 and p Boolean.
Combining positive and negative channels yields the signed GRU hold.
Its update gate is exactly one between loads, so no time-dependent decay
or tanh error occurs while holding.

Analogue states have scale 2^-18 and encounter at most five tanh operations.
Since |tanh(u)-u|<=|u|^3/3, the uniform output errors from this approximation
are at most [7.519e-11,4.366e-11,2.911e-11,6.549e-11].
These bounds do not depend on the sequence horizon. Ordinary float64
roundoff is far below the remaining 1e-4 tolerance.
"""
open("/work/design_certificate.txt","w").write(proof)
print("Saved /work/design_certificate.txt")
