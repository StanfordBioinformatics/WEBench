# WHY: Construct the GRU from the decoded equations and analytic error bounds, without behavioral fitting.
import numpy as np, json
A=dict(np.load("/work/canonical.npz"))
H=49
Wi=np.zeros((3*H,3)); Wh=np.zeros((3*H,H))
bi=np.zeros(3*H); bh=np.zeros(3*H)
Vo=np.zeros((4,H)); co=A["c"].copy()
# Defaults: reset=1, update=0, hence h_t=tanh(candidate).
bi[:H]=128.
bi[H:2*H]=-128.
G=128.
fsm=[3,9,10,12,16,17,26,29,35,36,39,40,44,45,49,51]
idx={old:new for new,old in enumerate(fsm)}
clock=16; firstpulse=17
delay=list(range(18,26))
read=26; once=27; hold1=28; hold2=29
count1=30; pulse1=31
count2=list(range(32,48)); pulse2=48
idx[37]=clock
def clear_r(i):
    Wi[i]=0; Wh[i]=0; bi[i]=0; bh[i]=0
def constant_one(i):
    bi[2*H+i]=32.
def bool_from_source(i,old):
    clear_r(i)
    Wi[i]=G*A["U"][old]
    for j in np.flatnonzero(A["W"][old]):
        Wh[i,idx[int(j)]]=G*A["W"][old,j]
    bi[i]=G*(A["b"][old]-.5)
    bh[2*H+i]=32.
for old in fsm:
    bool_from_source(idx[old],old)
constant_one(clock)
clear_r(firstpulse)
Wh[firstpulse,clock]=-G
bi[firstpulse]=G*.5
bh[2*H+firstpulse]=32.
eps=2.**-15
Wi[2*H+delay[0],2]=eps
for prev,i in zip(delay,delay[1:]):
    Wh[2*H+i,prev]=1.
# Gated signed delay read. Initial all-zero state also gives zero read.
clear_r(read)
flag=[3,12,39,44,51,9,10,17,35,40,16,29,36]
for old in flag:
    Wh[read,idx[old]]=G
bi[read]=-G*.5
Wh[2*H+read,delay[-1]]=1.
# Exact-hold signed registers: load from previous-step delay state.
for i,load,src in [(once,firstpulse,delay[0]),
                   (hold1,pulse1,delay[-1]),
                   (hold2,pulse2,delay[1])]:
    bi[H+i]=G*.5
    Wh[H+i,load]=-G
    Wh[2*H+i,src]=1.
bounds=[]
def counter(units,pulse,inc,N,step,amp):
    # For abstract count k:
    # k*step - step^3*k^2*(k+1)^2/12 <= h(k) <= k*step.
    k=N-1
    E=step**3*k*k*(k+1)*(k+1)/12.
    below=(k-1)*step
    above=k*step-E
    theta=(below+above)/2.
    m=len(units)
    margin=amp*m*(above-below)/2.
    offmax=amp*m*(k*step-theta)-512.
    assert margin>40 and offmax < -40
    for i in units:
        clear_r(i)
        Wh[i,units]=-amp
        bi[i]=amp*m*theta
        bi[H+i]=G*.5
        for j,w in inc.items(): Wh[H+i,j]=-G*w
        Wh[2*H+i,i]=1.
        bh[2*H+i]=step
    clear_r(pulse)
    Wh[pulse,units]=amp
    for j,w in inc.items(): Wh[pulse,j]+=512*w
    bi[pulse]=-amp*m*theta-512.
    bh[2*H+pulse]=32.
    bounds.append(dict(modulus=N,copies=m,step=step,error_bound=E,
                       threshold=theta,min_gate_margin=margin,
                       no_increment_max_logit=offmax))
B=[9,10,17,35,40]
counter([count1],pulse1,{idx[j]:1. for j in B},25,2.**-10,2.**17)
counter(count2,pulse2,{pulse1:1.},243,2.**-15,2.**19)
# Source output rewritten in terms of signed delays and whole held registers.
for old in fsm:
    Vo[:,idx[old]]=A["V"][:,old]
Vo[:,pulse1]=[2.,-1.,0.,-.5]
Vo[:,pulse2]=[0.,-1.,0.,0.]
Vo[:,delay[-1]]=np.array([0.,1.,0.,0.])/eps
Vo[:,read]=np.array([0.,0.,-2.,0.])/eps
Vo[:,once]=np.array([0.,-.5,1.5,-.5])/eps
Vo[:,hold1]=np.array([0.,0.,1.,0.])/eps
Vo[:,hold2]=np.array([-2.,-.5,0.,0.])/eps
out=dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=Vo,c=co)
np.savez("/work/answer.npz",**out)
meta=dict(fsm=idx,clock=clock,firstpulse=firstpulse,delay=delay,read=read,
          once=once,hold1=hold1,hold2=hold2,count1=count1,pulse1=pulse1,
          count2=count2,pulse2=pulse2,eps=eps,counter_bounds=bounds)
with open("/work/design.json","w") as f: json.dump(meta,f,indent=2)
print("Counter certificates:",json.dumps(bounds,indent=2))
print("Maximum absolute entry:",max(np.max(np.abs(v)) for v in out.values()))
print("Analogue absolute-error bound per signed feature:",
      "delay8",8*eps**2/3,"gated read / hold1",9*eps**2/3,
      "once",2*eps**2/3,"hold2",3*eps**2/3)
# Inputs for EXECUTE only; no network is run in this block.
rng=np.random.default_rng(135792468)
x=np.empty((8,4096,3))
x[:,:,:2]=rng.choice([-1.,1.],size=(8,4096,2))
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128.
np.save("/work/random_inputs.npy",x)
