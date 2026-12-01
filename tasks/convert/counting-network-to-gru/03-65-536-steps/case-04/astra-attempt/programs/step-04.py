# WHY: Construct the GRU analytically from the normalized circuit, without behavioral fitting.
import numpy as np, json
a=np.load("/work/normalized.npz")
H=50
wi=np.zeros((3*H,3),dtype=np.float64)
wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
v=np.zeros((4,H),dtype=np.float64)

# Default: reset gate one, update gate zero, candidate zero.
bi[:H]=64.
bi[H:2*H]=-64.
auto=[int(i) for i in a["auto"]]
mp={old:new for new,old in enumerate(auto)}
clock,impulse=20,21
count1,pulse1,count2,pulse2=22,23,24,25
delay=[26,27,28,29]
read,hold0,hold1,hold2=30,31,32,33
mapping={**mp,37:clock}

# Boolean source preactivations are integers, and active exactly when equal to one.
for old,new in mp.items():
    wi[new]=128.*a["U"][old]
    bi[new]=128.*(a["b"][old]-.5)
    for j in np.flatnonzero(a["W"][old]):
        wh[new,mapping[int(j)]]=128.*a["W"][old,j]
    bh[2*H+new]=32.
    v[:,new]=a["V"][:,old]

# Constant-one clock and first-step impulse.
bi[2*H+clock]=32.
bi[impulse]=64.
wh[impulse,clock]=-128.
bh[2*H+impulse]=32.

event1={mp[int(j)]:1. for j in auto if a["W"][12,j] == 1.}
event2={pulse1:1.}
counter_info=[]
for unit,pulse,modulus,denom,event in [
    (count1,pulse1,46,64,event1),
    (count2,pulse2,196,256,event2)]:
    alpha=1.-1./denom
    delta=1./denom
    logit_alpha=np.log(alpha/(1.-alpha))

    # z = 1 on hold, alpha on increment, 0 following a carry pulse.
    bi[H+unit]=64.
    for j,w in event.items():
        wh[H+unit,j]=(logit_alpha-64.)*w
    wh[H+unit,pulse]=-128.

    # n = 1 ordinarily; following a pulse n is zero or delta according to event.
    rr=np.arctanh(delta)/32.
    lr=np.log(rr/(1.-rr))
    bi[unit]=64.
    for j,w in event.items():
        wh[unit,j]=64.*w
    wh[unit,pulse]=lr-128.
    bh[2*H+unit]=32.

    # Detect old count modulus-1 together with an event, excluding reset steps.
    threshold=1.-.5*(alpha**(modulus-2)+alpha**(modulus-1))
    K=65536.
    bi[pulse]=-K*(threshold+1.)
    wh[pulse,unit]=K
    for j,w in event.items():
        wh[pulse,j]=K*w
    wh[pulse,pulse]=-K
    bh[2*H+pulse]=32.
    gap=.5*(alpha**(modulus-2)-alpha**(modulus-1))
    counter_info.append(dict(modulus=modulus,alpha=alpha,threshold=threshold,
                             count_detection_margin=gap,
                             minimum_detection_logit=K*gap))
v[:,pulse1]=a["V"][:,6]
v[:,pulse2]=a["V"][:,33]

# Small-amplitude signed analogue delay line.
eps=2.**-15
wi[2*H+delay[0],2]=eps
for prev,unit in zip(delay[:-1],delay[1:]):
    wh[2*H+unit,prev]=1.
v[:,delay[3]]=[0.,-1.5/eps,0.,0.]

# Gated fourth lag.
read_group=[int(j) for j in auto if a["W"][17,j] == 1.]
bi[read]=-64.
for j in read_group:
    wh[read,mp[j]]=128.
wh[2*H+read,delay[3]]=1.
v[:,read]=np.array([2.,0.,0.,1.5])/eps

# Native GRU holds replace each pair of nonnegative load/storage circuits.
for unit,trigger,src,coef in [
    (hold0,impulse,delay[0],[.5,0.,0.,0.]),
    (hold1,pulse1,delay[1],[-1.,0.,2.,0.]),
    (hold2,pulse2,delay[1],[.5,-1.,0.,2.])]:
    bi[H+unit]=64.
    wh[H+unit,trigger]=-128.
    wh[2*H+unit,src]=1.
    v[:,unit]=np.array(coef)/eps

out=dict(W_ih=wi,W_hh=wh,b_ih=bi,b_hh=bh,V=v,c=a["c"].copy())
np.savez("/work/answer.npz",**out)
metadata=dict(auto_map=mp,clock=clock,impulse=impulse,
              count1=count1,pulse1=pulse1,count2=count2,pulse2=pulse2,
              delays=delay,read=read,hold0=hold0,hold1=hold1,hold2=hold2,
              epsilon=eps,counters=counter_info)
with open("/work/design.json","w") as f: json.dump(metadata,f,indent=2)
print("Active units: 34; zero padding: 16")
print("Counter design:",counter_info)
print("Maximum weight magnitude:",max(np.max(np.abs(x)) for x in out.values()))
print("Analogue truncation bounds per output:",
      np.array([15.5,9.,6.,13.5])*eps**2/3.)
