# WHY: Construct GRU weights analytically from the recovered recurrences, without fitting or running a network.
import numpy as np, json
a=np.load("/work/normalized_weights.npz")
H=44
G=128.0
K=64.0
s=2.0**-18
Wi=np.zeros((3*H,3),dtype=np.float64)
Wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
Vo=np.zeros((4,H),dtype=np.float64)
bi[:H]=64.0       # reset=1 unless explicitly configured
bi[H:2*H]=-64.0  # update=0 unless explicitly configured

original_auto=[0,16,21,25,28,31,18,22,26,36,37,40]
auto_map={old:new for new,old in enumerate(original_auto)}
A=list(range(6)); B=[6,7]
started=12; first=13
bits64=list(range(14,20)); pulse64=20
bits98=list(range(21,28)); pulse98=28
delay=list(range(29,35))
hold_first=35; hold64=36; hold98=37; read=38
mapping={**auto_map,29:started}

# A binary ReLU transition with integer preactivation at most 1 becomes
# reset = 1[preactivation >= 1], candidate = tanh(64*reset).
for old,i in auto_map.items():
    Wi[i]=G*a["U"][old]
    bi[i]=G*(a["b"][old]-.5)
    for j in np.flatnonzero(a["W"][old]):
        assert int(j) in mapping
        Wh[i,mapping[int(j)]]=G*a["W"][old,j]
    bh[2*H+i]=K
    Vo[:,i]=a["V"][:,old]

bi[2*H+started]=K
Wh[2*H+first,started]=-K
bh[2*H+first]=K

# Modulo-64 binary counter: toggle bit i iff event and all lower bits.
for i,u in enumerate(bits64):
    bi[H+u]=G*(i+.5)
    Wh[H+u,bits64[:i]]=-G
    Wh[H+u,A]=-G
    Wh[2*H+u,u]=-K
    bh[2*H+u]=K
bi[pulse64]=-G*6.5
Wh[pulse64,bits64]=G
Wh[pulse64,A]=G
bh[2*H+pulse64]=K
Vo[:,pulse64]=a["V"][:,32]

# Second counter stores 0..98, with a reset on the step after pulse98.
# A pulse64 cannot occur on two consecutive steps.
for i,u in enumerate(bits98):
    bi[u]=G*.5
    Wh[u,pulse98]=-G
    bi[H+u]=G*(i+.5)
    Wh[H+u,bits98[:i]]=-G
    Wh[H+u,pulse64]=-G
    Wh[H+u,pulse98]=-G*(i+1)
    Wh[2*H+u,u]=-K
    bh[2*H+u]=K

# Equality to binary 97 (bits 0,5,6) AND the increment event.
bi[pulse98]=-G*3.5
for i,u in enumerate(bits98):
    Wh[pulse98,u]=G if i in (0,5,6) else -G
Wh[pulse98,pulse64]=G
bh[2*H+pulse98]=K
Vo[:,pulse98]=a["V"][:,24]

# Signed analogue delay line.
Wi[2*H+delay[0],2]=s
for i in range(1,6):
    Wh[2*H+delay[i],delay[i-1]]=1.0
Vo[:,delay[5]]=np.array([-.5,0,-2,.5])/s

# Exactly held values; only the loading step applies tanh.
for target,control,source,coefficient in [
    (hold_first,first,delay[0],[.5,0,-.5,0]),
    (hold64,pulse64,delay[1],[-.5,0,-2,0]),
    (hold98,pulse98,delay[3],[0,2,0,0]),
]:
    bi[H+target]=G*.5
    Wh[H+target,control]=-G
    Wh[2*H+target,source]=1.0
    Vo[:,target]=np.array(coefficient)/s

# Gated read-out of the last delay stage.
bi[read]=-G*.5
Wh[read,B]=G
Wh[2*H+read,delay[5]]=1.0
Vo[3,read]=.5/s

weights=dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=Vo,c=a["c"].copy())
for key,v in weights.items():
    assert v.dtype==np.float64 and np.all(np.isfinite(v))
    assert np.max(np.abs(v))<=2**20
np.savez("/work/answer.npz",**weights)
meta=dict(auto_original=original_auto,A=A,B=B,started=started,first=first,
          bits64=bits64,pulse64=pulse64,bits98=bits98,pulse98=pulse98,
          delay=delay,hold_first=hold_first,hold64=hold64,hold98=hold98,
          read=read,scale=s)
with open("/work/design.json","w") as f: json.dump(meta,f,indent=2)
print("Saved /work/answer.npz; active units=39; maximum weight=",
      max(float(np.max(np.abs(v))) for v in weights.values()))

# Generate test inputs only; no network is evaluated here.
rng=np.random.default_rng(20260803)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=rng.choice([-1.0,1.0],size=(8,4096,2))
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128.0
np.save("/work/random_inputs.npy",x)
print("Saved eight independent 4096-step input sequences from the stated law.")
