# WHY: Write the GRU directly from the normalized weight equations, and bound counter errors over all event histories.
import numpy as np, json, math
src=np.load("/work/normalized.npz")
groups=json.load(open("/work/groups.json"))
auto=sorted(sum(groups.values(), []))
amap={old:new for new,old in enumerate(auto)}
H=48
wi=np.zeros((3*H,3),dtype=np.float64)
wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
v=np.zeros((4,H),dtype=np.float64)
bi[:H]=100.0
bi[H:2*H]=-100.0
const,pulse,cf,ff,cs,fs=16,17,18,19,20,21
delay=list(range(22,28))
read,hold_initial,hold_fast,hold_slow=28,29,30,31
B=100.0
for old,i in amap.items():
    wi[i]=B*src["U"][old]
    bi[i]=B*(src["b"][old]-0.5)
    for j in np.flatnonzero(src["W"][old]):
        dest=const if j==21 else amap[int(j)]
        wh[i,dest]=B*src["W"][old,j]
    bh[2*H+i]=20.0
    v[:,i]=src["V"][:,old]
# A constant and a one-step startup pulse.
bi[2*H+const]=20.0
bi[pulse]=50.0
wh[pulse,const]=-100.0
bh[2*H+pulse]=20.0

K=float(2**20)
counter_specs=[
    (cf,ff,55,1.0e-4,[amap[j] for j in groups["C"]+groups["D"]]),
    (cs,fs,176,4.5e-5,[ff])]
cert=[]
for counter,flag,M,s,events in counter_specs:
    # Event-driven modulo counter. Its candidate resets on the final residue.
    bi[counter]=K*s*(M-1.5)
    wh[counter,counter]=-K
    bi[H+counter]=50.0
    for j in events: wh[H+counter,j]=-100.0
    wh[2*H+counter,counter]=1.0
    bh[2*H+counter]=s
    # Wrap pulse: conjunction of the final residue and the current event.
    bi[flag]=-K*s*(M-1.5)-2*K*s
    wh[flag,counter]=K
    for j in events: wh[flag,j]=2*K*s
    bh[2*H+flag]=20.0

    # Invariant: s*(k-E_k) <= counter <= s*(k+R), for integer residue k.
    # These are outer bounds, not evaluations on any input sequence.
    R=1e-4
    gamma=K*s
    leak=math.exp(-gamma*(0.5-R))
    E=(s*s/3)*sum((j+R)**3 for j in range(1,M))
    E+=(M-1)*(M-1+R)*leak
    # Include a deliberately generous float64 arithmetic allowance.
    E+=1e-8
    reset_bound=(M+R)*math.exp(-gamma*(0.5-E))
    false_flag_bound=20*leak+1e-14
    assert E<0.5 and reset_bound<R
    cert.append(dict(period=M,scale=s,residue_upper_slack=R,
                     residue_lower_error_bound=E,
                     reset_residue_bound=reset_bound,
                     false_flag_bound=false_flag_bound,
                     true_flag_reset_logit_lower=gamma*(0.5-E)))
# Signed analogue delay, using a small linearization scale.
sa=2.0**-17
wi[2*H+delay[0],2]=sa
for prev,i in zip(delay[:-1],delay[1:]):
    wh[2*H+i,prev]=1.0
# Gate the sixth delayed sample by the previous automaton's A-or-C state.
bi[read]=-50.0
for j in groups["A"]+groups["C"]: wh[read,amap[j]]=100.0
wh[2*H+read,delay[-1]]=1.0
# Sample-and-hold registers; update gates are saturated between loads.
for reg,trigger,from_unit in [
    (hold_initial,pulse,delay[0]),
    (hold_fast,ff,delay[4]),
    (hold_slow,fs,delay[0])]:
    bi[H+reg]=50.0
    wh[H+reg,trigger]=-100.0
    wh[2*H+reg,from_unit]=1.0
v[:,ff]=[0,0,-2,-0.5]
v[:,fs]=[0.5,-1,0,0]
v[:,delay[-1]]=np.array([0,2,0,0])/sa
v[:,read]=np.array([1.5,-2,0,0])/sa
v[:,hold_initial]=np.array([0,2,0,0])/sa
v[:,hold_fast]=np.array([0,0,0,1])/sa
v[:,hold_slow]=np.array([2,0.5,0,0])/sa
arrays=dict(W_ih=wi,W_hh=wh,b_ih=bi,b_hh=bh,V=v,c=src["c"].copy())
assert all(np.isfinite(a).all() and np.max(np.abs(a))<=2**20 for a in arrays.values())
np.savez("/work/answer.npz",**arrays)
meta=dict(auto=auto,amap=amap,constant=const,pulse=pulse,fast_counter=cf,
          fast_flag=ff,slow_counter=cs,slow_flag=fs,delay=delay,read=read,
          hold_initial=hold_initial,hold_fast=hold_fast,hold_slow=hold_slow,
          analogue_scale=sa,counter_certificate=cert)
json.dump(meta,open("/work/design.json","w"),indent=2)
print(json.dumps(meta,indent=2))
print("Largest tensor entry:", max(np.max(np.abs(a)) for a in arrays.values()))
print("Analogue error per tanh stage, in original units:", sa*sa/3)

# Prepare independent test inputs, without evaluating either network.
rng=np.random.default_rng(20261027)
x=np.empty((8,4096,3),dtype=np.float64)
x[:4,:,:2]=rng.choice([-1.0,1.0],size=(4,4096,2))
x[:4,:,2]=(2*rng.integers(0,128,size=(4,4096))-127)/128
for i,signs in enumerate([(-1,-1),(-1,1),(1,-1),(1,1)],start=4):
    x[i,:,:2]=signs
    x[i,:,2]=np.where(np.arange(4096)%2, -1.0, 1.0)
np.save("/work/probes.npy",x)
