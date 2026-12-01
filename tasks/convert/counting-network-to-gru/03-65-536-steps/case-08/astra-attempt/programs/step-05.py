# WHY: Construct GRU weights analytically from the recovered mechanism, without behavior fitting.
import numpy as np
src=np.load('/work/canonical.npz')
H=41
G=80.0
a=2.0**-18
Wi=np.zeros((3*H,3),dtype=np.float64)
Wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
V=np.zeros((4,H),dtype=np.float64)
c=src['c'].copy()

# Default: reset=1, update=0, candidate=0.
bi[:H]=40.0
bi[H:2*H]=-40.0

auto=[5,7,8,9,14,21,25,29,30,31,32,37]
idx={s:i for i,s in enumerate(auto)}
clock=12
pulse=13
bits24=list(range(14,19))
carry24=19
bits250=list(range(20,28))
terminal249=28
carry250=29
delay=list(range(30,34))
read=34
hold0,hold1,hold2=35,36,37
mapping=dict(idx)
mapping[18]=clock

def boolean_candidate(i, coef, bias, inp=None):
    # r is a Boolean predicate; tanh(20*r) is its 0/1 value in float64.
    bi[i]=G*bias
    Wh[i,:]=0.0
    for j,v in coef.items():
        Wh[i,j]=G*v
    if inp is not None:
        Wi[i,:]=G*np.asarray(inp)
    bh[2*H+i]=20.0

def update_predicate(i, coef, bias):
    # z=sig(G*(bias + sum(coef*h_prev))).
    bi[H+i]=G*bias
    Wh[H+i,:]=0.0
    for j,v in coef.items():
        Wh[H+i,j]=G*v

# Exact one-hot transition indicators from the canonical source equations.
for s,i in idx.items():
    coeff={mapping[j]:float(src['W'][s,j]) for j in np.flatnonzero(src['W'][s])}
    boolean_candidate(i,coeff,float(src['b'][s])-.5,src['U'][s])
bi[2*H+clock]=20.0
boolean_candidate(pulse,{clock:-1.0},.5)

B=[idx[j] for j in [8,14,30,31]]
C=[idx[j] for j in [7,32]]
S=[idx[j] for j in [5,7,9,21,25,29,32,37]]

# Bit candidates complement their previous Boolean value.
for i in bits24+bits250:
    boolean_candidate(i,{i:-1.0},.5)

# Modulo 24: low 3 bits cycle modulo 8; upper bits encode 0,1,2.
for k,i in enumerate(bits24):
    coef={j:-1.0 for j in B}
    for j in bits24[:min(k,3)]:
        coef[j]=-1.0
    if k<3:
        bias=k+.5
    elif k==3:
        bias=3.5
        coef[bits24[4]]=1.0
    else:
        bias=4.5
        coef[bits24[3]]=-1.0
        coef[bits24[4]]=-1.0
    update_predicate(i,coef,bias)
coef={j:1.0 for j in B+bits24[:3]+[bits24[4]]}
boolean_candidate(carry24,coef,-4.5)

# Modulo 250, with a held predicate identifying the terminal value 249.
for k,i in enumerate(bits250):
    coef={j:-1.0 for j in bits250[:k]}
    if k==0:
        coef[carry24]=-1.0
        bias=.5
    elif k in (1,2):
        coef[carry24]=-1.0
        coef[terminal249]=1.0
        bias=k+.5
    else:
        coef[carry24]=-(k+1.0)
        coef[terminal249]=-float(k)
        bias=2*k+.5
    update_predicate(i,coef,bias)

# On a tick, new count is 249 exactly when the old count was 248.
coef={j:(1.0 if k>=3 else -1.0) for k,j in enumerate(bits250)}
boolean_candidate(terminal249,coef,-4.5)
update_predicate(terminal249,{carry24:-1.0},.5)
boolean_candidate(carry250,{carry24:1.0,terminal249:1.0},-1.5)

# Signed analogue delay, gated readout, and three exact-hold registers.
Wi[2*H+delay[0],2]=a
for prev,cur in zip(delay[:-1],delay[1:]):
    Wh[2*H+cur,prev]=1.0
bi[read]=-G*.5
for j in S:
    Wh[read,j]=G
Wh[2*H+read,delay[3]]=1.0

for dest,origin,event in [
    (hold0,delay[0],pulse),
    (hold1,delay[2],carry24),
    (hold2,delay[3],carry250),
]:
    Wh[2*H+dest,origin]=1.0
    update_predicate(dest,{event:-1.0},.5)

# Canonical output map after combining positive/negative analogue pairs.
V[0,hold1]=2/a
V[0,hold2]=1/a
V[0,read]=.5/a
V[1,hold1]=-2/a
V[1,delay[3]]=1/a
V[1,read]=1/a
V[1,carry24]=-2
V[2,delay[3]]=-1/a
V[2,S]=2
V[2,B]=1
V[2,carry250]=1
V[3,C+B]=1
V[3,hold0]=-1/a
V[3,hold2]=-2/a

answer=dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=V,c=c)
np.savez('/work/answer.npz',**answer)
np.savez('/work/design_indices.npz',auto=np.array(auto),bits24=bits24,bits250=bits250,
         B=B,C=C,S=S,delay=delay,scale=np.array(a))
print("Active units: 38; padded units: 3")
print("Maximum absolute weight:",max(np.max(np.abs(v)) for v in answer.values()))
print("Analytic tanh-only output error bounds:",
      a*a*np.array([15.5,17,4,12])/3)
print("Shapes:",{k:v.shape for k,v in answer.items()})
