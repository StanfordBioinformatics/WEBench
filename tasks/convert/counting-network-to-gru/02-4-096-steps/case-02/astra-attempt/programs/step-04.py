# WHY: Construct weights from the normalized circuit and stated tanh-cancellation design, and generate legal test inputs without evaluating any network.
import numpy as np, json
S=np.load("/work/normalized.npz")
H=51
A=[4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
dfa={src:i for i,src in enumerate(A)}
boot,once=16,17
c1a,c1b,p1=18,19,20
c2a,c2b,p2=21,22,23
delay=list(range(24,32))
read,hold0,hold1,hold2=32,33,34,35
sc=1e-4
s=0.00016
logic_gain=128.
counter_gain=96.
Wih=np.zeros((3*H,3),np.float64)
Whh=np.zeros((3*H,H),np.float64)
bih=np.zeros(3*H,np.float64)
bhh=np.zeros(3*H,np.float64)
V=np.zeros((4,H),np.float64)
bih[:H]=64.           # reset=1 by default
bih[H:2*H]=-64.       # update=0 by default
for src,i in dfa.items():
    Wih[i]=logic_gain*S["U"][src]
    bih[i]=logic_gain*(S["b"][src]-.5)
    for srcj,j in dfa.items():
        Whh[i,j]=logic_gain*S["W"][src,srcj]
    Whh[i,boot]=logic_gain*S["W"][src,2]
    bhh[2*H+i]=20.    # candidate tanh(20*r), hence exactly Boolean
    V[:,i]=S["V"][:,src]
bih[2*H+boot]=20.
bih[once]=64.
Whh[once,boot]=-128.
bhh[2*H+once]=20.
def counter(a,b,p,M,event):
    lin=np.array(event,dtype=np.float64,copy=True)
    lin[a]+=4/(3*s)
    lin[b]+=-1/(6*s)
    lin[p]-=M
    Whh[2*H+a]=s*lin
    Whh[2*H+b]=2*s*lin
    Whh[p]=counter_gain*lin
    bih[p]=-counter_gain*(M-.5)
    bhh[2*H+p]=20.
event=np.zeros(H)
for src,i in dfa.items():
    event[i]=S["W"][33,src]
counter(c1a,c1b,p1,139,event)
event=np.zeros(H); event[p1]=1.
counter(c2a,c2b,p2,69,event)
V[:,p1]=S["V"][:,12]
V[:,p2]=S["V"][:,21]
Wih[2*H+delay[0],2]=sc
for i,j in zip(delay[1:],delay[:-1]):
    Whh[2*H+i,j]=1.
bih[read]=-64.
for src,i in dfa.items():
    Whh[read,i]=128*S["W"][39,src]
Whh[2*H+read,delay[7]]=1.
for dest,trigger,lag in [(hold0,once,0),(hold1,p1,6),(hold2,p2,1)]:
    bih[H+dest]=64.
    Whh[H+dest,trigger]=-128.
    Whh[2*H+dest,delay[lag]]=1.
V[1,delay[7]]=-1.5/sc
V[3,read]=1.5/sc
V[2,hold0]=2/sc
V[:,hold1]=np.array([0.,-2.,-1.,2.])/sc
V[:,hold2]=np.array([0.,2.,0.,1.])/sc
out=dict(W_ih=Wih,W_hh=Whh,b_ih=bih,b_hh=bhh,V=V,c=S["c"].copy())
np.savez("/work/answer.npz",**out)
with open("/work/design.json","w") as f:
    json.dump(dict(dfa=dfa,boot=boot,once=once,
                   c1=[c1a,c1b,p1],c2=[c2a,c2b,p2],
                   delay=delay,read=read,holds=[hold0,hold1,hold2],
                   analogue_scale=sc,counter_scale=s),f,indent=2)
print("weight maxima:",{k:float(np.max(np.abs(v))) for k,v in out.items()})
print("nonzero elements:",{k:int(np.count_nonzero(v)) for k,v in out.items()})
rng=np.random.default_rng(740123)
X=np.empty((16,4096,3),np.float64)
X[:,:,:2]=2*rng.integers(0,2,size=(16,4096,2))-1
X[:,:,2]=(2*rng.integers(0,128,size=(16,4096))-127)/128
np.save("/work/random_a.npy",X[:8])
np.save("/work/random_b.npy",X[8:])
# Additional stress sequences: all four constant sign pairs, alternating signs,
# and periodic sign patterns, with legal analogue endpoints/ramps.
Y=np.empty((8,4096,3),np.float64)
t=np.arange(4096)
for i,(u,v) in enumerate([(-1,-1),(-1,1),(1,-1),(1,1)]):
    Y[i,:,0]=u; Y[i,:,1]=v
    Y[i,:,2]=[-1.,1.,-127/128,127/128][i]
for i in range(4,8):
    Y[i,:,0]=2*((t//(i-3))%2)-1
    Y[i,:,1]=2*((t//(i-2))%2)-1
    Y[i,:,2]=(2*(t%128)-127)/128
np.save("/work/stress.npy",Y)
print("Wrote candidate and 24 test sequences.")
