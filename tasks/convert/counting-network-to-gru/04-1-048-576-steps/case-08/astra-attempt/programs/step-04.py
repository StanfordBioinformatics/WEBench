# WHY: Construct the GRU analytically from the normalized source mechanisms.
# No outputs, activations, examples, or fitted parameters are used.
import numpy as np, json
a=np.load("/work/normalized.npz")
H=41
K=128.0
eps=2.0**-19
Wih=np.zeros((3*H,3),dtype=np.float64)
Whh=np.zeros((3*H,H),dtype=np.float64)
bih=np.zeros(3*H,dtype=np.float64)
bhh=np.zeros(3*H,dtype=np.float64)
V=np.zeros((4,H),dtype=np.float64)
c=a["c"].copy()

# Default reset=1, update=0, candidate=0.
bih[:H]=128.0
bih[H:2*H]=-128.0

auto_src=[5,7,8,9,14,21,25,29,30,31,32,37]
amap={s:i for i,s in enumerate(auto_src)}
alive,pulse=12,13
delay=[14,15,16,17]
gated,once,hold1,hold2=18,19,20,21
counter1=[22,23,24,25,26]  # binary residue modulo 24
carry1=27
low2=28
digits2=[[29,30,31],[32,33,34],[35,36,37]] # three binary-coded base-5 digits
carry2=38
smap={**amap,18:alive,39:pulse}

def affine_gate(row, coeff, bias, input_coeff=None):
    Whh[row,:]=0.0
    Wih[row,:]=0.0
    for j,v in coeff.items():
        Whh[row,j]=K*v
    bih[row]=K*bias
    bhh[row]=0.0
    if input_coeff is not None:
        Wih[row,:]=K*np.asarray(input_coeff)

def digital_candidate(i):
    # tanh(32*r) is exactly 0 or 1 for a saturated Boolean reset gate.
    bhh[2*H+i]=32.0

def update_when(i, coeff, threshold):
    # update z=0 when score > threshold, otherwise hold z=1.
    affine_gate(H+i,{j:-v for j,v in coeff.items()},threshold)

def complement_candidate(i, inhibiting):
    digital_candidate(i)
    affine_gate(i,{j:-1.0 for j in inhibiting},0.5)

# Copy the source automaton as threshold gates on its integer preactivations.
for src,i in amap.items():
    coeff={smap[int(j)]:a["W"][src,j] for j in np.flatnonzero(a["W"][src])}
    affine_gate(i,coeff,a["b"][src]-0.5,a["U"][src])
    digital_candidate(i)
    V[:,i]=a["V"][:,src]

# Constant one and one-step initialization pulse.
bih[2*H+alive]=32.0
affine_gate(pulse,{alive:-1.0},0.5)
digital_candidate(pulse)

# Modulo-24 counter: three low bits and a two-bit modulo-3 high digit.
event1={amap[j]:1.0 for j in [8,14,30,31]}
for k in range(3):
    i=counter1[k]
    coeff=dict(event1)
    coeff.update({j:1.0 for j in counter1[:k]})
    update_when(i,coeff,k+0.5)
    complement_candidate(i,[i])

coeff=dict(event1)
coeff.update({j:1.0 for j in counter1[:3]})
update_when(counter1[3],coeff,3.5)
complement_candidate(counter1[3],counter1[3:5])

coeff=dict(event1)
coeff.update({j:1.0 for j in counter1})
update_when(counter1[4],coeff,4.5)
complement_candidate(counter1[4],[counter1[4]])

coeff=dict(event1)
coeff.update({j:1.0 for j in counter1[:3]+[counter1[4]]})
affine_gate(carry1,coeff,-4.5)
digital_candidate(carry1)
V[:,carry1]=a["V"][:,28]

# Modulo-250 counter in radix (2,5,5,5).
update_when(low2,{carry1:1.0},0.5)
complement_candidate(low2,[low2])

for k,dbits in enumerate(digits2):
    req=[carry1,low2]+[d[2] for d in digits2[:k]]
    m=len(req)

    # Base-5 low bit flips except at the terminal digit 4, where it stays zero.
    update_when(dbits[0],{j:1.0 for j in req},m-0.5)
    complement_candidate(dbits[0],[dbits[0],dbits[2]])

    coeff={j:1.0 for j in req+[dbits[0]]}
    update_when(dbits[1],coeff,m+0.5)
    complement_candidate(dbits[1],[dbits[1]])

    # High bit flips at digit 3 or 4, only when all incoming carry terms hold.
    coeff={j:2.0 for j in req}
    coeff.update({dbits[0]:1.0,dbits[1]:1.0,dbits[2]:2.0})
    update_when(dbits[2],coeff,2*m+1.5)
    complement_candidate(dbits[2],[dbits[2]])

req=[carry1,low2]+[d[2] for d in digits2]
affine_gate(carry2,{j:1.0 for j in req},-(len(req)-0.5))
digital_candidate(carry2)
V[:,carry2]=a["V"][:,27]

# Signed analogue delay: h[d_j] approximates eps*x[t-j].
Wih[2*H+delay[0],2]=eps
for prev,i in zip(delay[:-1],delay[1:]):
    Whh[2*H+i,prev]=1.0
V[:,delay[3]]=a["V"][:,3]/eps

# Automaton-gated fifth delay.
nonB=[5,7,9,21,25,29,32,37]
affine_gate(gated,{amap[j]:1.0 for j in nonB},-0.5)
Whh[2*H+gated,delay[3]]=1.0
V[:,gated]=a["V"][:,38]/eps

# Exact holding through z=1; load a signed delayed sample through z=0.
for i,trigger,srcdelay,outsrc in [
    (once,pulse,delay[0],10),
    (hold1,carry1,delay[2],1),
    (hold2,carry2,delay[3],33)]:
    update_when(i,{trigger:1.0},0.5)
    Whh[2*H+i,srcdelay]=1.0
    V[:,i]=a["V"][:,outsrc]/eps

arrays=dict(W_ih=Wih,W_hh=Whh,b_ih=bih,b_hh=bhh,V=V,c=c)
for name,x in arrays.items():
    assert x.dtype==np.float64 and np.all(np.isfinite(x))
    assert np.max(np.abs(x))<=2**20
np.savez("/work/answer.npz",**arrays)
mapping=dict(automaton=amap,alive=alive,pulse=pulse,delay=delay,gated=gated,
             once=once,hold1=hold1,hold2=hold2,counter1=counter1,carry1=carry1,
             low2=low2,digits2=digits2,carry2=carry2,eps=eps)
with open("/work/design_map.json","w") as f: json.dump(mapping,f,indent=2)
print("Saved /work/answer.npz")
print("Functional units: 39; inert units: 2")
print("Maximum coefficient:",max(np.max(np.abs(x)) for x in arrays.values()))
print("Analytic tanh-error bounds per output:",
      np.array([15.5,17,4,12])*eps**2/3)
