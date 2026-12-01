# WHY: Write GRU weights from the verified mechanism and generate inputs for EXECUTE.
import numpy as np, json
H=51
wi=np.zeros((3*H,3),dtype=np.float64)
wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
out=np.zeros((4,H),dtype=np.float64)
bi[:H]=100.0                 # reset gate defaults to exactly one
bi[H:2*H]=-100.0             # update gate defaults to exactly zero
K=100.0; B=30.0; s=2.0**-18
source_groups={"A":[5,23,40,42,45,49],"B":[31,44],
               "C":[26,41],"D":[4,6,16,22,28,37]}
trans={
    "A":{(-1,-1):31,(-1,1):16,(1,-1):4,(1,1):49},
    "B":{(-1,-1):5,(-1,1):42,(1,-1):23,(1,1):28},
    "C":{(-1,-1):37,(-1,1):44,(1,-1):6,(1,1):26},
    "D":{(-1,-1):41,(-1,1):40,(1,-1):22,(1,1):45}}
sid=sorted(sum(source_groups.values(),[]))
mapping={j:i for i,j in enumerate(sid)}
groups={g:[mapping[j] for j in js] for g,js in source_groups.items()}
init,p0=16,17
bits1=list(range(18,26)); p1=26
bits2=list(range(27,34)); p2=34
delay=list(range(35,43)); read=43
hold0,hold1,hold2=44,45,46
def binary_candidate(i):
    bh[2*H+i]=B
for g, ts in trans.items():
    for signs, oldid in ts.items():
        i=mapping[oldid]
        binary_candidate(i)
        bi[i]=-3*K
        wh[i,groups[g]]=2*K
        wi[i,:2]=K*np.array(signs)
        if g=="A":
            bi[i]+=2*K
            wh[i,init]=-2*K
bi[2*H+init]=B
binary_candidate(p0)
bi[p0]=K/2
wh[p0,init]=-K
def counter(bits,pulse,M,event):
    for k,i in enumerate(bits):
        binary_candidate(i)
        bi[i]=K/2
        wh[i,i]=-K
        if k==0:
            # At a delayed reset of an odd modulus, bit zero becomes the event.
            bi[i]=-K/2
            for j in event: wh[i,j]+=K
            wh[i,pulse]+=K
        zi=H+i
        bi[zi]=K*(k+.5)
        for j in bits[:k]: wh[zi,j]-=K
        for j in event: wh[zi,j]-=K
        wh[zi,pulse]+=K*(k+1)*(-1 if ((M>>k)&1) else 1)
    binary_candidate(pulse)
    bi[pulse]=-K*(M-.5)
    for k,j in enumerate(bits): wh[pulse,j]=K*(2**k)
    for j in event: wh[pulse,j]+=K
    wh[pulse,pulse]=-K*M
counter(bits1,p1,139,groups["A"]+groups["D"])
counter(bits2,p2,69,[p1])
wi[2*H+delay[0],2]=s
for i,j in zip(delay[1:],delay[:-1]): wh[2*H+i,j]=1
bi[read]=-K/2
wh[read,groups["A"]+groups["C"]+groups["D"]]=K
wh[2*H+read,delay[7]]=1
for i,p,j in [(hold0,p0,delay[0]),(hold1,p1,delay[6]),(hold2,p2,delay[1])]:
    bi[H+i]=K/2
    wh[H+i,p]=-K
    wh[2*H+i,j]=1
for g,v in [("A",2),("C",-2),("D",1)]: out[0,groups[g]]=v
out[0,p1]=-1
out[1,p1]=1; out[1,delay[7]]=-1.5/s
out[:,hold0]=np.array([0,0,2,0])/s
out[:,hold1]=np.array([0,-2,-1,2])/s
out[:,hold2]=np.array([0,2,0,1])/s
out[3,read]=1.5/s; out[3,p2]=1
c=np.array([-1,.5,1,.5],dtype=np.float64)
answer=dict(W_ih=wi,W_hh=wh,b_ih=bi,b_hh=bh,V=out,c=c)
np.savez("/work/answer.npz",**answer)
meta=dict(mapping=mapping,groups=groups,init=init,p0=p0,bits1=bits1,p1=p1,
          bits2=bits2,p2=p2,delay=delay,read=read,hold0=hold0,hold1=hold1,
          hold2=hold2,scale=s)
with open("/work/design.json","w") as f: json.dump(meta,f)
print("Largest weight:",max(float(np.max(np.abs(a))) for a in answer.values()))
print("Analytic analogue truncation bounds:",
      np.array([0,34,12,32.5])*s*s/3)
rng=np.random.default_rng(20260103)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,size=(8,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
np.save("/work/random_inputs.npy",x)
print("Wrote answer and eight public-law test sequences.")
