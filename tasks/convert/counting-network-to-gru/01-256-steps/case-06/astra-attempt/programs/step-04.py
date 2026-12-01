# WHY: Construct the GRU directly from the normalized weight equations and analytic bounds; generate inputs without evaluating either network.
import numpy as np, json
q=np.load("/work/normalized_source.npz")
H=45
K=80.0
ea=2.0**-18
ec=5.0*2.0**-16
Wi=np.zeros((3*H,3),dtype=np.float64)
Wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
Vo=np.zeros((4,H),dtype=np.float64)
bi[:H]=64.0                 # reset = 1 by default
bi[H:2*H]=-64.0             # update = 0 by default

groups=[[1,10,22,23],[5,9,14,35],[17,18,29,33],[11,37,38,40]]
auto=sum(groups,[])
mapping={old:i for i,old in enumerate(auto)}
flag,pulse=16,17
C,P,D,Q=18,19,20,21
d0,d1,d2,read,once,regC,regD=22,23,24,25,26,27,28
mapping[12]=flag
mapping[21]=pulse

# Booleanized source transition units: source preactivation is 1 or <=0.
for old in auto+[21]:
    i=mapping[old]
    Wi[i]=K*q["U"][old]
    bi[i]=K*(q["b"][old]-.5)
    for j in np.flatnonzero(q["W"][old]):
        Wh[i,mapping[int(j)]]=K*q["W"][old,j]
    bh[2*H+i]=32.0
    Vo[:,i]=q["V"][:,old]
bi[2*H+flag]=32.0

# Small-amplitude counter and saturated carry bit, modulus 85.
trigger=[mapping[i] for i in groups[0]+groups[2]]
Wh[2*H+C,C]=1.0
Wh[2*H+C,trigger]=ec
Wh[2*H+C,P]=-85.0*ec
bi[P]=-84.5*K
Wh[P,C]=K/ec
Wh[P,trigger]=K
Wh[P,P]=-85.0*K
bh[2*H+P]=32.0

# Cascaded modulus-109 counter.
Wh[2*H+D,D]=1.0
Wh[2*H+D,P]=ec
Wh[2*H+D,Q]=-109.0*ec
bi[Q]=-108.5*K
Wh[Q,D]=K/ec
Wh[Q,P]=K
Wh[Q,Q]=-109.0*K
bh[2*H+Q]=32.0
Vo[:,P]=q["V"][:,32]
Vo[:,Q]=q["V"][:,8]

# Signed analogue delay line and automaton-gated read.
Wi[2*H+d0,2]=ea
Wh[2*H+d1,d0]=1.0
Wh[2*H+d2,d1]=1.0
bi[read]=-.5*K
Wh[read,[mapping[i] for i in groups[0]]]=K
Wh[2*H+read,d2]=1.0

# Exact-hold update gates. Candidate reads a delayed signed sample.
for i,event,datum in [(once,pulse,d0),(regC,P,d1),(regD,Q,d1)]:
    bi[H+i]=.5*K
    Wh[H+i,event]=-K
    Wh[2*H+i,datum]=1.0

Vo[:,d2]=np.array([0,-.5,-.5,0])/ea
Vo[:,read]=np.array([0,0,0,.5])/ea
Vo[:,once]=np.array([2,0,0,0])/ea
Vo[:,regC]=np.array([-1.5,-1,0,0])/ea
Vo[:,regD]=np.array([1.5,1,0,1])/ea

weights=dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=Vo,c=q["c"].copy())
assert all(a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=2**20
           for a in weights.values())
np.savez("/work/answer.npz",**weights)
with open("/work/design.json","w") as f:
    json.dump(dict(auto=auto,mapping=mapping,flag=flag,pulse=pulse,C=C,P=P,D=D,Q=Q,
                   d0=d0,d1=d1,d2=d2,read=read,once=once,regC=regC,regD=regD,
                   analogue_scale=ea,counter_scale=ec,slope=K),f,indent=2)
print("Maximum weight:",max(np.max(np.abs(a)) for a in weights.values()))
bound=256*ec**2*85**3/3
print("Counter drift bound:",bound)
print("Minimum true-carry reset preactivation:",K*(.5-bound))
print("Analogue output bound:",(13/3)*ea**2)

rng=np.random.default_rng(502105)
x=np.empty((8,256,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,size=(8,256,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(8,256))-127)/128
np.save("/work/random_inputs.npy",x)

stress=np.empty((8,256,3),dtype=np.float64)
for i,(a,b) in enumerate([(1,1),(1,-1),(-1,1),(-1,-1)]):
    stress[i,:,0]=a
    stress[i,:,1]=b
    stress[i,:,2]=np.where(np.arange(256)%2,1.,-1.)
stress[4:,:,:2]=2*rng.integers(0,2,size=(4,256,2))-1
stress[4,:,2]=1.
stress[5,:,2]=-1.
stress[6,:,2]=np.linspace(-1,1,256)
stress[7,:,2]=(2*rng.integers(0,128,size=256)-127)/128
np.save("/work/stress_inputs.npy",stress)
print("Wrote answer.npz and two input sets; no networks evaluated.")
