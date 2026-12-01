# WHY: Construct the GRU analytically from normalized weights, with no behavioral fitting.
import numpy as np, json, math
from fractions import Fraction
N=np.load('/work/normalized_source.npz')
H=51
Wih=np.zeros((3*H,3)); Whh=np.zeros((3*H,H))
bih=np.zeros(3*H); bhh=np.zeros(3*H)
V=np.zeros((4,H)); c=N['c'].copy()
bih[:H]=80.0             # reset=1 unless overridden
bih[H:2*H]=-80.0         # update=0 unless overridden
auto=N['auto'].tolist()
mapping={i:j for j,i in enumerate(auto)}
one,start=16,17
mapping.update({2:one,36:start})
lanes1=list(range(18,24)); p1=24
lanes2=list(range(25,31)); p2=31
delay=list(range(32,40))
holds=[40,41,42]; read=43
mapping.update({12:p1,21:p2})

def binary_unit(i, hh, inp=None, bias=0.0):
    """Indicator of affine expression >= 1/2, on Boolean/integer invariants."""
    Whh[i]=80*np.asarray(hh)
    Wih[i]=0 if inp is None else 80*np.asarray(inp)
    bih[i]=80*(bias-.5)
    bhh[2*H+i]=20.0

for src in auto:
    vec=np.zeros(H)
    for j in np.flatnonzero(N['A'][src]):
        assert j in mapping
        vec[mapping[j]]+=N['A'][src,j]
    binary_unit(mapping[src],vec,N['B'][src],N['b'][src])
bih[2*H+one]=20.0
vec=np.zeros(H); vec[one]=-1
binary_unit(start,vec,bias=1.0)

# Richardson weights at zero for the six squared scales.
scales=np.array([2.0**(-8-i) for i in range(6)])
q=[Fraction(1,4**i) for i in range(6)]
alpha=[]
for i in range(6):
    a=Fraction(1)
    for j in range(6):
        if i!=j:a*=q[j]/(q[j]-q[i])
    alpha.append(a)
af=np.array([float(a) for a in alpha])
decoder=af/scales
print("Richardson coefficients:",[str(a) for a in alpha])
print("scales:",scales)
assert sum(alpha)==1
for power in range(1,6):
    assert sum(alpha[i]*q[i]**power for i in range(6))==0

increment1=np.zeros(H)
for src in auto:increment1[mapping[src]]=N['A'][33,src]
increment2=np.zeros(H);increment2[p1]=1
for lanes,pulse,modulus,inc in [(lanes1,p1,139,increment1),(lanes2,p2,69,increment2)]:
    pred=inc.copy()
    pred[lanes]+=decoder
    pred[pulse]-=modulus
    for i,s in zip(lanes,scales):Whh[2*H+i]=s*pred
    # Predicate: predicted count exceeds modulus - 1/2.
    binary_unit(pulse,pred,bias=1-modulus)

analog_scale=2.0**-18
Wih[2*H+delay[0],2]=analog_scale
for prev,i in zip(delay,delay[1:]):Whh[2*H+i,prev]=1
for unit,control,tap in zip(holds,[start,p1,p2],[delay[0],delay[6],delay[1]]):
    bih[H+unit]=40.0
    Whh[H+unit,control]=-80.0
    Whh[2*H+unit,tap]=1.0

read_pred=np.zeros(H)
for src in auto:read_pred[mapping[src]]=N['A'][39,src]
Whh[read]=80*read_pred; bih[read]=-40.0
Whh[2*H+read,delay[7]]=1.0

# Recover output weights by exact linear identities for signed pairs and held sums.
for src in auto:V[:,mapping[src]]=N['V'][:,src]
V[:,p1]=N['V'][:,12]; V[:,p2]=N['V'][:,21]
assert np.array_equal(N['V'][:,18],-N['V'][:,25])
V[:,delay[7]]=N['V'][:,18]/analog_scale
for unit,lp,lm,sp,sm in zip(holds,[32,15,8],[13,43,9],[1,38,29],[35,51,17]):
    assert np.array_equal(N['V'][:,lp],N['V'][:,sp])
    assert np.array_equal(N['V'][:,lp],-N['V'][:,lm])
    assert np.array_equal(N['V'][:,lp],-N['V'][:,sm])
    V[:,unit]=N['V'][:,lp]/analog_scale
assert np.array_equal(N['V'][:,39],-N['V'][:,3])
V[:,read]=N['V'][:,39]/analog_scale

tensors=dict(W_ih=Wih,W_hh=Whh,b_ih=bih,b_hh=bhh,V=V,c=c)
for key,a in tensors.items():
    assert a.dtype==np.float64 and np.all(np.isfinite(a)) and np.max(abs(a))<=2**20
    print(key,a.shape,"max entry",np.max(abs(a)))
np.savez('/work/answer.npz',**tensors)
meta=dict(auto=auto,one=one,start=start,lanes1=lanes1,p1=p1,lanes2=lanes2,p2=p2,
          delay=delay,holds=holds,read=read,scales=scales.tolist(),
          alpha=[str(a) for a in alpha],decoder=decoder.tolist(),analog_scale=analog_scale)
with open('/work/design.json','w') as f:json.dump(meta,f,indent=2)
# Analytic truncation bound for the compensated tanh map, not a trajectory calculation.
coef13=Fraction(21844,6081075)
for modulus in [139,69]:
    bound=float(coef13)*np.prod(scales**2)*(modulus+.01)**13
    print("Counter",modulus,"per-step truncation bound",bound,
          "horizon truncation bound",bound*2**20)
print("Analogue bound per output (9 tanh stages, summed absolute output coefficients):",
      np.sum(abs(V[:,delay+holds+[read]]),axis=1)*analog_scale*9*analog_scale**2/3)
