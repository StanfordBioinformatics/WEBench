# WHY: Construct a GRU analytically from the normalized source mechanisms, without fitting behavior.
import numpy as np, json
a=dict(np.load("/work/canonical.npz"))
H=48
Wi=np.zeros((3*H,3),np.float64)
Wh=np.zeros((3*H,H),np.float64)
bi=np.zeros(3*H,np.float64)
bh=np.zeros(3*H,np.float64)
V=np.zeros((4,H),np.float64)
c=a["c"].copy()
# Default: reset=1, update=0, candidate=0.
bi[:H]=40
bi[H:2*H]=-40
auto=[int(i) for i in a["auto"]]
amap={old:new for new,old in enumerate(auto)}
C,START,A,P,B,Q=16,17,18,19,20,21
D=list(range(22,28))
READ,R1,R2,R3=28,29,30,31
mapping={**amap,21:C}
# Boolean units: candidate=tanh(40 * reset), reset thresholds exact binary logic.
for old,new in amap.items():
    Wi[new]=80*a["U"][old]
    bi[new]=80*(a["b"][old]-.5)
    for j in np.flatnonzero(a["W"][old]):
        Wh[new,mapping[int(j)]]=80*a["W"][old,j]
    bh[2*H+new]=40
    V[:,new]=a["V"][:,old]
# Constant and first-step clock pulse.
bi[2*H+C]=40
bi[START]=40
Wh[START,C]=-80
bh[2*H+START]=40
# Counters: A += event - 55P; B += P - 176Q.
s=2.0**-13
K=128.
event=[12,16,29,35,39,46]
Wh[2*H+A,A]=1
Wh[2*H+A,P]=-55*s
for old in event:
    Wh[2*H+A,amap[old]]=s
bi[P]=-54.5*K
Wh[P,A]=K/s
Wh[P,P]=-55*K
for old in event:
    Wh[P,amap[old]]=K
bh[2*H+P]=40
Wh[2*H+B,B]=1
Wh[2*H+B,P]=s
Wh[2*H+B,Q]=-176*s
bi[Q]=-175.5*K
Wh[Q,B]=K/s
Wh[Q,P]=K
Wh[Q,Q]=-176*K
bh[2*H+Q]=40
# Six signed delay units, representing delta * x_{t-d}[2].
delta=2.0**-18
Wi[2*H+D[0],2]=delta
for j in range(1,6):
    Wh[2*H+D[j],D[j-1]]=1
# Gated delayed readout: g(previous automaton) * delay_5(previous).
gate=[11,12,17,35,39,40,45]
bi[READ]=-40
for old in gate:
    Wh[READ,amap[old]]=80
Wh[2*H+READ,D[5]]=1
# Three signed sample-and-hold registers.
for reg,trigger,delay in [(R1,START,D[0]),(R2,P,D[4]),(R3,Q,D[0])]:
    bi[H+reg]=40
    Wh[H+reg,trigger]=-80
    Wh[2*H+reg,delay]=1
# Linear output assembled from the source's paired ReLU units.
V[0,READ]=1.5/delta
V[0,R3]=2/delta
V[0,Q]=.5
V[1,D[5]]=2/delta
V[1,READ]=-2/delta
V[1,R1]=2/delta
V[1,R3]=.5/delta
V[1,Q]=-1
V[2,P]=-2
V[3,P]=-.5
V[3,R2]=1/delta
out=dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=V,c=c)
np.savez("/work/answer.npz",**out)
meta=dict(auto=amap,constant=C,start=START,counter1=A,pulse1=P,
          counter2=B,pulse2=Q,delays=D,read=READ,registers=[R1,R2,R3],
          counter_scale=s,analogue_scale=delta)
with open("/work/design.json","w") as f:json.dump(meta,f,indent=2)
# Domain-wide numerical bounds, not network evaluations.
counter_error_bound=256*s*s*55**3/3
analogue_error_bound=(2*6+2*7+2*2+.5*2)*delta*delta/3
print("counter drift bound",counter_error_bound)
print("minimum first-counter true-gate argument", K*(.5-counter_error_bound))
print("analogue output error bound",analogue_error_bound)
for k,v in out.items():
    print(k,v.shape,v.dtype,"max_abs",np.max(np.abs(v)))
