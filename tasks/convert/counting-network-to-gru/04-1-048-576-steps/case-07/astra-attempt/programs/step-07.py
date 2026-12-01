# WHY: Analyze Pass 2 and perform activation-region MILP bounds over all Boolean counter states.
# This certifies the fixed design's local transition relations; it does not execute a network on inputs.
import numpy as np, json
from scipy.optimize import milp, Bounds, LinearConstraint

p=np.load("/work/pass_2.npz")
err=np.abs(p["answer__outputs"]-p["source__outputs"])
print("Pass 2 maximum output error:",float(err.max()))
print("Pass 2 per-output maxima:",err.max(axis=(0,1)))
print("Pass 2 RMS:",float(np.sqrt(np.mean(err**2))))
print("Pass 2 steps exceeding 1e-4:",int(np.any(err>1e-4,axis=-1).sum()))
scale=np.load("/work/normalized_weights.npz")["scale"]
m=json.load(open("/work/design.json"))
hs=p["source__state"]/scale[None,None,:]
hg=p["answer__state"]
print("Pass 2 automaton error:",np.max(np.abs(hg[:,:,:12]-hs[:,:,m["auto_original"]])))
print("Pass 2 pulse64 error:",np.max(np.abs(hg[:,:,m["pulse64"]]-hs[:,:,32])))
print("Pass 2 counter64 representation error:",
      np.max(np.abs(hg[:,:,m["bits64"]]@np.exp2(np.arange(6))
                    +64*hg[:,:,m["pulse64"]]-hs[:,:,4])))
print("Pass 2 counter98 representation error:",
      np.max(np.abs(hg[:,:,m["bits98"]]@np.exp2(np.arange(7))-hs[:,:,10])))
print("Largest observed second-counter value:",np.max(hs[:,:,10]))

class BooleanRegions:
    def __init__(self):
        self.names=[]; self.rows=[]; self.lo=[]; self.hi=[]
    def var(self,name):
        self.names.append(name)
        return len(self.names)-1
    def constraint(self,d,lo=-np.inf,hi=np.inf):
        self.rows.append(d); self.lo.append(lo); self.hi.append(hi)
    def AND(self,name,pos=(),neg=()):
        y=self.var(name)
        for x in pos: self.constraint({y:1,x:-1},hi=0)
        for x in neg: self.constraint({y:1,x:1},hi=1)
        d={y:1}
        for x in pos: d[x]=d.get(x,0)-1
        for x in neg: d[x]=d.get(x,0)+1
        self.constraint(d,lo=1-len(pos))
        return y
    def OR(self,name,pos=()):
        y=self.var(name)
        for x in pos: self.constraint({y:1,x:-1},lo=0)
        d={y:1}
        for x in pos: d[x]=d.get(x,0)-1
        self.constraint(d,hi=0)
        return y
    def extrema(self,d):
        n=len(self.names)
        A=np.zeros((len(self.rows),n))
        for i,row in enumerate(self.rows):
            for j,v in row.items(): A[i,j]=v
        objective=np.zeros(n)
        for j,v in d.items(): objective[j]=v
        constraint=LinearConstraint(A,self.lo,self.hi)
        vals=[]
        for sign in (1.,-1.):
            result=milp(sign*objective,integrality=np.ones(n),
                        bounds=Bounds(np.zeros(n),np.ones(n)),
                        constraints=constraint,
                        options={"mip_rel_gap":0.0,"time_limit":30.0})
            assert result.success, result.message
            assert result.mip_gap==0.0
            vals.append(float(sign*result.fun))
        return vals

cert={}
for modulus,nbits in [(64,6),(98,7)]:
    model=BooleanRegions()
    bits=[model.var(f"bit{i}") for i in range(nbits)]
    event=model.var("increment_event")
    reset=model.var("old_overflow") if modulus==98 else None
    C={bits[i]:2**i for i in range(nbits)}
    if reset is not None:
        # Reachable invariant: C in 0..98 and old_overflow iff C=98.
        # old_overflow excludes an increment, since upstream pulses are nonconsecutive.
        model.constraint({**C,reset:-98},lo=0)
        model.constraint({**C,reset:-1},hi=97)
        model.constraint({event:1,reset:1},hi=1)
    newbits=[]
    for i,b in enumerate(bits):
        carry=model.AND(f"carry{i}",pos=[event]+bits[:i])
        if reset is None:
            update=carry
            loaded=model.AND(f"load{i}",pos=[update],neg=[b])
        else:
            update=model.OR(f"update{i}",pos=[carry,reset])
            candidate=model.AND(f"candidate{i}",neg=[reset,b])
            loaded=model.AND(f"load{i}",pos=[update,candidate])
        held=model.AND(f"held{i}",pos=[b],neg=[update])
        newbits.append(model.OR(f"next_bit{i}",pos=[loaded,held]))
    if modulus==64:
        pulse=model.AND("next_pulse",pos=bits+[event])
        E={**C,event:1,pulse:-64}
    else:
        pulse=model.AND("next_pulse",pos=[bits[i] for i in (0,5,6)]+[event],
                        neg=[bits[i] for i in (1,2,3,4)])
        E={**C,event:1,reset:-98}
    mismatch={u:2**i for i,u in enumerate(newbits)}
    for u,v in E.items(): mismatch[u]=mismatch.get(u,0)-v
    recurrence=model.extrema(mismatch)
    assert max(abs(v) for v in recurrence)<1e-7
    cert[f"counter{modulus}_recurrence_error_range"]=recurrence
    print(f"MILP counter{modulus}: next-count recurrence error range =",recurrence)
    if modulus==98:
        erange=model.extrema(E)
        # E - 97 <= pulse; 98*pulse <= E, with E an integer in [0,98].
        d1=E.copy(); d1[pulse]=d1.get(pulse,0)-1
        d2={u:-v for u,v in E.items()}; d2[pulse]=d2.get(pulse,0)+98
        max_lower_violation=model.extrema(d1)[1]-97
        max_upper_violation=model.extrema(d2)[1]
        assert erange[0]>=-1e-7 and erange[1]<=98+1e-7
        assert max_lower_violation<1e-7 and max_upper_violation<1e-7
        cert["counter98_next_count_range"]=erange
        cert["counter98_pulse_inequality_maxima"]=[max_lower_violation,max_upper_violation]
        print("MILP counter98: next-count range =",erange,
              "; pulse-equivalence inequality maxima =",max_lower_violation,max_upper_violation)

# Scalar numerical properties of the prescribed nonlinearities.
sig=lambda v: (1+np.tanh(v/2))/2
assert sig(64.)==1. and sig(-64.)==0. and np.tanh(64.)==1.
print("Scalar saturation check: sig(+64)=1, sig(-64)=0, tanh(64)=1.")

# |tanh(u)-u| <= |u|^3/3, |u| <= s.
# Columns: delay5, first hold, counter64 hold, counter98 hold, gated read.
path_lengths=np.array([6,2,3,5,7])
out_coeffs=np.array([[-.5,.5,-.5,0,0],
                     [0,0,0,2,0],
                     [-2,-.5,-2,0,0],
                     [.5,0,0,0,.5]])
analytic_bound=np.abs(out_coeffs)@(path_lengths*m["scale"]**2/3)
print("Horizon-independent real-arithmetic analogue bounds:",analytic_bound)
print("Conservative allowance including floating-point roundoff: 1e-9 per output.")
cert["analogue_real_arithmetic_bounds"]=analytic_bound.tolist()
cert["pass2_max_error"]=float(err.max())
cert["pass2_per_output"]=err.max(axis=(0,1)).tolist()
with open("/work/certificates.json","w") as f: json.dump(cert,f,indent=2)
print("Saved /work/certificates.json. Submission weights remain unchanged.")
