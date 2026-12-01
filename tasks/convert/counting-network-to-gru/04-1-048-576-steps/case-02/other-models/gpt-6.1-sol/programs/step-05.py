# WHY: Write GRU weights directly from the decoded mechanism, and generate test inputs without running any network.
import numpy as np, json
D=np.load("/work/normalized.npz")
A,B,d,C=D["W"],D["U"],D["b"],D["V"]
H=51
wi=np.zeros((3*H,3),dtype=np.float64)
wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
out=np.zeros((4,H),dtype=np.float64)
bi[:H]=80.0
bi[H:2*H]=-80.0

auto=[4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
mp={s:i for i,s in enumerate(auto)}
const, first=16,17
mp[2]=const
delay=list(range(18,26))
gated=26
once,hold1,hold2=27,28,29
count1,pulse1,count2,pulse2=30,31,32,33
sa=2.0**-16
sc=8.0e-5

for src in auto:
    i=mp[src]
    wi[i]=80*B[src]
    bi[i]=80*(d[src]-.5)
    for j in np.flatnonzero(A[src]):
        assert int(j) in mp
        wh[i,mp[int(j)]]=80*A[src,j]
    bh[2*H+i]=20
    out[:,i]=C[:,src]

bi[2*H+const]=20
bi[first]=40
wh[first,const]=-80
bh[2*H+first]=20

wi[2*H+delay[0],2]=sa
for k in range(1,8):
    wh[2*H+delay[k],delay[k-1]]=1

read_group=[s for s in auto if s not in (31,44)]
bi[gated]=-40
for s in read_group:
    wh[gated,mp[s]]=80
wh[2*H+gated,delay[7]]=1

for unit,trigger,tap,coef in [
    (once,first,0,[0,0,2,0]),
    (hold1,pulse1,6,[0,-2,-1,2]),
    (hold2,pulse2,1,[0,2,0,1])
]:
    bi[H+unit]=40
    wh[H+unit,trigger]=-80
    wh[2*H+unit,delay[tap]]=1
    out[:,unit]=np.array(coef,dtype=np.float64)/sa

event1={mp[s]:1.0 for s in auto if A[33,s]!=0}
event2={pulse1:1.0}
def counter(c,p,mod,event):
    gain=80.0
    bi[c]=gain*(mod-.5)
    wh[c,c]=-gain/sc
    bi[H+c]=40
    for e,v in event.items():
        wh[c,e]=-gain*v
        wh[H+c,e]=-80*v
    wh[2*H+c,c]=1
    bh[2*H+c]=sc
    bi[p]=-gain*(mod-.5)
    wh[p,c]=gain/sc
    for e,v in event.items():
        wh[p,e]=gain*v
    bh[2*H+p]=20

counter(count1,pulse1,139,event1)
counter(count2,pulse2,69,event2)
out[:,pulse1]=[-1,1,0,0]
out[:,pulse2]=[0,0,0,1]
out[:,delay[7]]=[0,-1.5/sa,0,0]
out[:,gated]=[0,0,0,1.5/sa]
arrays=dict(W_ih=wi,W_hh=wh,b_ih=bi,b_hh=bh,V=out,c=D["c"].copy())
assert all(a.dtype==np.float64 and np.isfinite(a).all() and abs(a).max()<=2**20 for a in arrays.values())
np.savez("/work/answer.npz",**arrays)
labels=dict(auto=auto,const=const,first=first,delay=delay,gated=gated,once=once,
            hold1=hold1,hold2=hold2,count1=count1,pulse1=pulse1,count2=count2,pulse2=pulse2,
            analogue_scale=sa,counter_scale=sc,event1=list(event1))
with open("/work/design.json","w") as f: json.dump(labels,f,indent=2)

rng=np.random.default_rng(20260301)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=rng.choice([-1.,1.],size=(8,4096,2))
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
for k,sgn in enumerate([(1,1),(1,-1),(-1,1),(-1,-1)],4):
    x[k,:,:2]=sgn
np.save("/work/test_inputs.npy",x)
print("Saved answer; maximum weight:",max(abs(a).max() for a in arrays.values()))
print("Active units: 34 of 51")
for m in [139,69]:
    n=m-1
    drift=sc**2*n**2*(n+1)**2/12
    margin=.5-drift
    print("Counter",m,"one-cycle tanh deficit bound",drift,
          "reset-logit lower bound",80*margin,
          "reset residue bound (count units)",m*np.exp(-80*margin))
print("Analogue path bound per decoded tanh stage:",sa**2/3)
