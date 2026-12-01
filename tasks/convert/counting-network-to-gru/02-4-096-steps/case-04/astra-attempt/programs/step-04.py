# WHY: Construct GRU weights analytically from the canonical source equations.
# No examples, network executions, or behavioral fitting are used.
import numpy as np, json
s=np.load("/work/canonical.npz")
A,U,b,Vs,c=[s[k] for k in ["W","U","b","V","c"]]
auto=s["auto"].astype(int)
H=50
Wi=np.zeros((3*H,3),dtype=np.float64)
Wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
Vo=np.zeros((4,H),dtype=np.float64)
K=128.0
B=32.0
alpha=2.0**-18

# Default: reset gate exactly one, update gate exactly zero.
bi[:H]=64.0
bi[H:2*H]=-64.0
amap={int(j):i for i,j in enumerate(auto)}
bits1=list(range(20,26))
bits2=list(range(26,34))
p1,p2,constant,first=34,35,36,37
delay=list(range(38,42))
hold0,hold1,hold2,gated=42,43,44,45
mapping={**amap,37:constant}

def reset_linear(i, coeff, bias, inp=None):
    Wh[i,:]=0
    for j,v in coeff.items():
        Wh[i,j]=K*v
    bi[i]=K*bias
    if inp is not None:
        Wi[i,:]=K*np.asarray(inp)

def boolean_candidate(i):
    # n = tanh(32*r) is exactly 0 or 1 for saturated r.
    bh[2*H+i]=B

# Canonical ReLU automaton preactivations are integers <=1.
# Threshold at 1/2 preserves their Boolean values.
for old,new in amap.items():
    coeff={mapping[int(j)]:float(A[old,j]) for j in np.flatnonzero(A[old])}
    reset_linear(new,coeff,float(b[old]-.5),U[old])
    boolean_candidate(new)
    Vo[:,new]=Vs[:,old]

# Permanent one, and one-step initialization pulse.
boolean_candidate(constant)
reset_linear(first,{constant:-1},.5)
boolean_candidate(first)

d1={amap[int(j)]:float(A[6,j]) for j in auto if A[6,j]}
d2={p1:1.0}

def add(d,j,v):
    d[j]=d.get(j,0.0)+v

def make_counter(bits,pulse,period,driver):
    # Bits encode source count in 0..period. A pulse at period resets
    # on the following step, with that step's driver retained.
    for k,bit in enumerate(bits):
        # Update iff a binary carry occurs, or previous pulse requests reset.
        expr=dict(driver)
        for low in bits[:k]:
            add(expr,low,1.0)
        add(expr,pulse,k+1.0)
        for j,v in expr.items():
            Wh[H+bit,j]=-K*v
        bi[H+bit]=K*(k+.5)
        if k==0:
            # On update, LSB becomes driver AND NOT old LSB.
            cand=dict(driver)
            add(cand,bit,-1.0)
            reset_linear(bit,cand,-.5)
        else:
            # On a normal carry toggle; on a reset write zero.
            reset_linear(bit,{bit:-1.0,pulse:-1.0},.5)
        boolean_candidate(bit)
    # Pulse iff decoded previous count + driver - period*old_pulse >= period.
    coeff=dict(driver)
    for k,bit in enumerate(bits):
        add(coeff,bit,2.0**k)
    add(coeff,pulse,-float(period))
    reset_linear(pulse,coeff,-period+.5)
    boolean_candidate(pulse)

make_counter(bits1,p1,46,d1)
make_counter(bits2,p2,196,d2)
Vo[:,p1]=Vs[:,6]
Vo[:,p2]=Vs[:,33]

# Signed analogue delay line: alpha*x_t through alpha*x_(t-3).
Wi[2*H+delay[0],2]=alpha
for j,prev in zip(delay[1:],delay[:-1]):
    Wh[2*H+j,prev]=1.0

# Sample-and-hold: gate=0 only on the load pulse; otherwise gate=1 exactly.
for dest,trigger,src in [(hold0,first,delay[0]),
                         (hold1,p1,delay[1]),
                         (hold2,p2,delay[1])]:
    Wh[H+dest,trigger]=-K
    bi[H+dest]=K*.5
    Wh[2*H+dest,src]=1.0

# Gated analogue readout uses the previous automaton predicate and delay.
gpred={amap[int(j)]:float(A[17,j]) for j in auto if A[17,j]}
reset_linear(gated,gpred,-.5)
Wh[2*H+gated,delay[3]]=1.0

# Merge the source's positive/negative delay and hold representations.
Vo[:,delay[3]]=Vs[:,5]/alpha
Vo[:,hold0]=Vs[:,24]/alpha
Vo[:,hold1]=Vs[:,9]/alpha
Vo[:,hold2]=Vs[:,3]/alpha
Vo[:,gated]=Vs[:,17]/alpha
assert np.array_equal(Vs[:,5],-Vs[:,16])
assert np.array_equal(Vs[:,24],Vs[:,26])
assert np.array_equal(Vs[:,24],-Vs[:,0])
assert np.array_equal(Vs[:,24],-Vs[:,22])
for pos,neg,regpos,regneg in [(9,25,43,36),(3,31,41,27)]:
    assert np.array_equal(Vs[:,pos],-Vs[:,neg])
    assert np.array_equal(Vs[:,pos],Vs[:,regpos])
    assert np.array_equal(Vs[:,pos],-Vs[:,regneg])
assert np.array_equal(Vs[:,17],-Vs[:,42])

ans=dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=Vo,c=c.copy())
for name,a in ans.items():
    assert a.dtype==np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a))<=2**20
np.savez("/work/answer.npz",**ans)
meta=dict(auto=auto.tolist(),amap=amap,bits1=bits1,bits2=bits2,
          p1=p1,p2=p2,constant=constant,first=first,delay=delay,
          hold0=hold0,hold1=hold1,hold2=hold2,gated=gated,alpha=alpha)
with open("/work/design.json","w") as f:
    json.dump(meta,f,indent=2)
print("Written /work/answer.npz")
print("Used units:",46,"; zero unused units:",list(range(46,50)))
print("Maximum weight magnitude:",max(np.max(np.abs(a)) for a in ans.values()))
print("Analytic tanh-only output error bounds:",
      np.array([15.5,9.,6.,13.5])*alpha**2/3)
print("Saturation constants:",np.tanh(B),(1+np.tanh(-64/2))/2,
      (1+np.tanh(64/2))/2)
