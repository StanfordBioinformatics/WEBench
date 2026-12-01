# WHY: Construct GRU weights from the recovered equations and analytic error bounds;
# generate test inputs without running either network.
import numpy as np, json
D=np.load("/work/canonical.npz")
A,B,d,C=D["A"],D["B"],D["d"],D["C"]
auto=D["auto"].tolist()
H=50
K=128.0
ec=2.0**-13
ea=2.0**-18
wi=np.zeros((3*H,3), dtype=np.float64)
wh=np.zeros((3*H,H), dtype=np.float64)
bi=np.zeros(3*H, dtype=np.float64)
bh=np.zeros(3*H, dtype=np.float64)
vo=np.zeros((4,H), dtype=np.float64)
co=D["c"].copy()
bi[:H]=64.0                    # default reset = 1
bi[H:2*H]=-64.0                # default update = 0

ix={old:new for new,old in enumerate(auto)}
one,first_pulse,count,pulse=20,21,22,23
delay=[24,25,26,27]
read,first_hold,count_hold=28,29,30
ix[37]=one

# Every automaton row has integer preactivation, positive exactly when it is 1.
for old in auto:
    j=ix[old]
    wi[j]=K*B[old]
    bi[j]=K*(d[old]-.5)
    for src in np.flatnonzero(A[old]):
        assert int(src) in ix
        wh[j,ix[int(src)]]=K*A[old,src]
    bh[2*H+j]=64.0
    vo[:,j]=C[:,old]

# Check the five transition groups form a partition, using weights only.
groups={}
for old in auto:
    key=(tuple(A[old]),float(d[old]))
    groups.setdefault(key,[]).append(old)
assert len(groups)==5
parent_coverage=np.zeros(48)
for (row,bias),members in groups.items():
    row=np.array(row)
    assert len(members)==4
    assert set(tuple(B[i,:2]) for i in members)=={(-.5,-.5),(-.5,.5),(.5,-.5),(.5,.5)}
    parent_coverage += (row>0)
assert np.all(parent_coverage[auto]==1)

# Bootstrap constant and first-step pulse.
bi[2*H+one]=64.0
bi[first_pulse]=K*.5
wh[first_pulse,one]=-K
bh[2*H+first_pulse]=64.0

# Primary counter, with no output dependence on its approximate value.
wh[2*H+count,count]=1.0
wh[2*H+count,pulse]=-46.0*ec
event=[int(j) for j in auto if A[12,j]!=0]
for old in event:
    assert A[12,old]==1
    wh[2*H+count,ix[old]]=ec

# Exact pulse: threshold the counter's next affine value at 45.5.
bi[pulse]=-K*45.5
wh[pulse,count]=K/ec
wh[pulse,pulse]=-46.0*K
for old in event:
    wh[pulse,ix[old]]=K
bh[2*H+pulse]=64.0
vo[:,pulse]=C[:,6]

# Signed analogue delay line.
wi[2*H+delay[0],2]=ea
for j,prev in zip(delay[1:],delay[:-1]):
    wh[2*H+j,prev]=1.0
vo[1,delay[3]]=-1.5/ea

# Gated fourth-delay readout.
gate=[int(j) for j in auto if A[17,j]!=0]
assert all(A[17,j]==A[42,j]==1 for j in gate)
bi[read]=-K*.5
for old in gate:
    wh[read,ix[old]]=K
wh[2*H+read,delay[3]]=1.0
vo[:,read]=np.array([2.,0.,0.,1.5])/ea

# Exact update gates retain analogue samples without repeated tanh distortion.
for register,trigger,src in [(first_hold,first_pulse,delay[0]),
                             (count_hold,pulse,delay[1])]:
    bi[H+register]=K*.5
    wh[H+register,trigger]=-K
    wh[2*H+register,src]=1.0
vo[:,first_hold]=np.array([.5,0.,0.,0.])/ea
vo[:,count_hold]=np.array([-1.,0.,2.,0.])/ea

out=dict(W_ih=wi,W_hh=wh,b_ih=bi,b_hh=bh,V=vo,c=co)
assert all(a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=2**20
           for a in out.values())
np.savez("/work/answer.npz",**out)
meta=dict(auto=auto,auto_mapping={str(k):v for k,v in ix.items()},one=one,
          first_pulse=first_pulse,count=count,pulse=pulse,delay=delay,
          read=read,first_hold=first_hold,count_hold=count_hold,
          counter_scale=ec,analogue_scale=ea)
with open("/work/design.json","w") as f: json.dump(meta,f,indent=2)

T=256
E=T*ec**2*46**3/3
print("Active units:",31,"of",H)
print("Counter error bound:",E,"minimum pulse-logit magnitude:",K*(.5-E))
print("Analogue output error bounds, excluding floating-point rounding:",
      ea**2*np.array([14/3,2,2,2.5]))
print("Maximum second counter value by horizon:", (T-1)//46)
print("Largest parameter magnitude:",max(np.max(np.abs(a)) for a in out.values()))

rng=np.random.default_rng(913705)
x=np.empty((16,T,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,size=(16,T,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(16,T))-127)/128
np.save("/work/test_a.npy",x[:8])
np.save("/work/test_b.npy",x[8:])
