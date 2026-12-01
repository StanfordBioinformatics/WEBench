# WHY: Construct the GRU directly from the normalized weight equations and stated
# small-signal/saturated-gate design. Generate test inputs without running networks.
import numpy as np, json
d=np.load("/work/normalized_source.npz")
A,B,b,Vs=d["W"],d["U"],d["b"],d["V"]
H=46
Wi=np.zeros((3*H,3),dtype=np.float64)
Wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
V=np.zeros((4,H),dtype=np.float64)
bi[:H]=64.0
bi[H:2*H]=-64.0
autos=[5,16,17,19,23,24,29,32,33,36,37,42]
mapping={src:i for i,src in enumerate(autos)}
D,initial_pulse=12,13
delays=list(range(14,22))
count,pulse,once,sample,gated=22,23,24,25,26
mapping[46]=D
K=128.0
a=2.0**-16
s=2.0**-13
# Boolean automaton: normalized preactivation is integer, positive iff equal to 1.
for src in autos:
    i=mapping[src]
    bi[i]=K*(b[src]-0.5)
    Wi[i]=K*B[src]
    for j in np.flatnonzero(A[src]):
        assert int(j) in mapping
        Wh[i,mapping[int(j)]]=K*A[src,j]
    bh[2*H+i]=32.0
    V[:,i]=Vs[:,src]
# Constant and first-step-only pulse.
bi[2*H+D]=32.0
bi[initial_pulse]=K*0.5
Wh[initial_pulse,D]=-K
bh[2*H+initial_pulse]=32.0
# Eight-step signed delay.
Wi[2*H+delays[0],2]=a
for previous,current in zip(delays[:-1],delays[1:]):
    Wh[2*H+current,previous]=1.0
# First counter: C' = C + event - 49*pulse.
event_sources=[17,32,33,37,42]
assert all(Vs[2,j]==1 for j in event_sources)
Wh[2*H+count,count]=1.0
Wh[2*H+count,pulse]=-49*s
for src in event_sources:
    Wh[2*H+count,mapping[src]]=s
# Pulse iff the corresponding integer counter preactivation is at least 49.
bi[pulse]=-K*48.5
Wh[pulse,count]=K/s
Wh[pulse,pulse]=-K*49
for src in event_sources:
    Wh[pulse,mapping[src]]=K
bh[2*H+pulse]=32.0
# Exact saturated update gates implement sample-and-hold.
for cell,trigger,delay in [(once,initial_pulse,delays[0]),(sample,pulse,delays[2])]:
    bi[H+cell]=K*0.5
    Wh[H+cell,trigger]=-K
    Wh[2*H+cell,delay]=1.0
# Gated signed readout of the preceding eight-step delay.
gate_sources=[5,17,23,24,29,32,33,37,42]
bi[gated]=-K*0.5
for src in gate_sources:
    Wh[gated,mapping[src]]=K
Wh[2*H+gated,delays[-1]]=1.0
# Combine the normalized source readouts, omitting the unreachable slow pulse/register.
V[0,delays[-1]]=-1/a
V[1,pulse]=1.0
V[1,sample]=0.5/a
V[2,once]=-1/a
V[3,once]=2/a
V[2,gated]=0.5/a
V[3,gated]=1.5/a
out=dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=V,c=d["c"].copy())
assert all(x.dtype==np.float64 and np.all(np.isfinite(x)) and np.max(np.abs(x))<=2**20
           for x in out.values())
np.savez("/work/answer.npz",**out)
design=dict(automaton=mapping,constant=D,initial_pulse=initial_pulse,delays=delays,
            count=count,pulse=pulse,once=once,sample=sample,gated=gated,
            analog_scale=a,counter_scale=s,slope=K,used_units=27,horizon=256)
with open("/work/design.json","w") as f: json.dump(design,f,indent=2)
print("Written /work/answer.npz; used 27 cells plus 19 zero cells.")
print("Maximum parameter:",max(np.max(np.abs(x)) for x in out.values()))
print("Counter error bound:",256*50**3*s*s/3)
print("Conservative analog output bound:",(1.5*9+2*2)*a*a/3)
rng=np.random.default_rng(80319)
x=np.empty((8,256,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,size=(8,256,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(8,256))-127)/128
np.save("/work/random_inputs.npy",x)
# Stress cases include all four fixed sign pairs and deterministic switching patterns.
q=np.empty_like(x)
q[:,:,2]=np.where(np.arange(256)[None,:]%2,1.0,-1.0)
for i,pair in enumerate([(1,1),(1,-1),(-1,1),(-1,-1)]):
    q[i,:,:2]=pair
for i in range(4,8):
    t=np.arange(256)
    q[i,:,0]=np.where((t//(i-3))%2,1.0,-1.0)
    q[i,:,1]=np.where((t//(2*i-5))%2,1.0,-1.0)
q[4,:,0]=-1
q[4,:,1]=1
q[4,:,2]=1
q[5,:128,0]=-1
q[5,:128,1]=1
q[5,128:,0]=1
q[5,128:,1]=-1
q[5,:,2]=-1
np.save("/work/stress_inputs.npy",q)
