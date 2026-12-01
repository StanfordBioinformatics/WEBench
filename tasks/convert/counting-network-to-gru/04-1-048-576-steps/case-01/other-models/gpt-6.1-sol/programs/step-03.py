# WHY: Write the analytically specified GRU conversion; weights are derived solely from the source mechanism and counter bounds.
import numpy as np, json
s=np.load("/work/canonical.npz")
H=48
Wi=np.zeros((3*H,3),dtype=np.float64)
Wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
Vo=np.zeros((4,H),dtype=np.float64)
co=s["c"].copy()
# Default: reset gate 1, update gate 0, candidate 0.
bi[:H]=128.
bi[H:2*H]=-128.
auto=s["auto"].astype(int).tolist()
idx={old:j for j,old in enumerate(auto)}
C,I=16,17
A1,B1,P1=18,19,20
A2,B2,P2=21,22,23
D=list(range(24,30))
READ,FIRST,HOLD55,HOLD176=30,31,32,33
# Boolean transition indicators via reset-gated constant candidates.
for old,j in idx.items():
    Wi[j]=128*s["U"][old]
    for oldprev,k in idx.items():
        Wh[j,k]=128*s["W"][old,oldprev]
    Wh[j,C]=128*s["W"][old,21]
    bi[j]=128*(s["b"][old]-.5)
    bh[2*H+j]=32.
    Vo[:,j]=s["V"][:,old]
# Startup constant and first-step pulse.
bi[2*H+C]=32.
bi[I]=64.
Wh[I,C]=-128.
bh[2*H+I]=32.
eps=1e-4
thresholds=np.load("/work/counter_thresholds.npy")
event1={idx[i]:1. for i in [12,16,29,35,39,46]}
event2={P1:1.}
for N,A,B,P,event,theta in [(55,A1,B1,P1,event1,thresholds[0]),
                           (176,A2,B2,P2,event2,thresholds[1])]:
    # B_t = eps * event_{t-1}.
    bi[B]=-64.
    for k,v in event.items():
        Wh[B,k]=128*v
    bh[2*H+B]=np.arctanh(eps)
    # A integrates previous B, holding exactly between increments and resetting on P.
    bi[A]=64.
    Wh[A,P]=-128.
    bi[H+A]=48.
    Wh[H+A,B]=-96./eps
    Wh[H+A,P]=-96.
    Wh[2*H+A,A]=1.
    Wh[2*H+A,B]=1.
    # Overflow pulse classifies the new count with a certified separating threshold.
    bi[P]=-1e6*theta
    Wh[P,A]=1e6
    Wh[P,B]=1e6
    for k,v in event.items():
        Wh[P,k]+=1e6*eps*v
    Wh[P,P]=-1e6*(2*N*eps)
    bh[2*H+P]=32.
# Signed analogue delay, scaled to keep tanh effectively linear.
a=4e-6
Wi[2*H+D[0],2]=a
for j in range(1,6):
    Wh[2*H+D[j],D[j-1]]=1.
# Read the six-step delayed analogue channel when the source read mask is active.
bi[READ]=-64.
for old in [11,12,17,35,39,40,45]:
    Wh[READ,idx[old]]=128.
Wh[2*H+READ,D[5]]=1.
# Exact holds (z=1) except at their respective loading events.
for target,trigger,delay in [(FIRST,I,D[0]),(HOLD55,P1,D[4]),(HOLD176,P2,D[0])]:
    bi[H+target]=64.
    Wh[H+target,trigger]=-128.
    Wh[2*H+target,delay]=1.
# Recovered linear readout.
Vo[0,READ]=1.5/a
Vo[1,READ]=-2/a
Vo[1,D[5]]=2/a
Vo[1,FIRST]=2/a
Vo[3,HOLD55]=1/a
Vo[0,HOLD176]=2/a
Vo[1,HOLD176]=.5/a
Vo[2,P1]=-2.
Vo[3,P1]=-.5
Vo[0,P2]=.5
Vo[1,P2]=-1.
out=dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=Vo,c=co)
for name,v in out.items():
    assert v.dtype==np.float64 and np.all(np.isfinite(v))
    assert np.max(np.abs(v))<=2**20
np.savez("/work/answer.npz",**out)
metadata=dict(auto=idx,constant=C,initial_pulse=I,
              counter55=[A1,B1,P1],counter176=[A2,B2,P2],
              delay=D,read=READ,first=FIRST,hold55=HOLD55,hold176=HOLD176,
              eps=eps,analogue_scale=a)
with open("/work/design.json","w") as f:
    json.dump(metadata,f,indent=2)
# Prepare independent public-law sequences for EXECUTE only.
rng=np.random.default_rng(730291)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,size=(8,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128.
np.save("/work/test_inputs.npy",x)
print("Saved /work/answer.npz; used units 0..33; max weight",
      max(np.max(np.abs(v)) for v in out.values()))
print("Input file:",x.shape)
