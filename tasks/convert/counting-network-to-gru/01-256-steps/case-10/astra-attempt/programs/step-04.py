# WHY: Construct weights from the normalized mechanism, verify the linear output identity,
# and calculate domain-wide approximation bounds. No networks are run.
import numpy as np, json
d=np.load("/work/normalized.npz")
A,U,b,V0,c=(d[k] for k in ["W","U","b","V","c"])
H=49
tr=[3,9,10,12,16,17,26,29,35,36,39,40,44,45,49,51]
ix={src:j for j,src in enumerate(tr)}
started,first=16,17
delay=list(range(18,26))
countP,p,countQ,q=26,27,28,29
read,once,holdP,holdQ=30,31,32,33
ix[37]=started
groups={"A":[3,12,39,44,51], "B":[9,10,17,35,40],
        "C":[16,29,36], "D":[26,45,49]}
alpha=2.0**-18
eta=2.0**-13
G=128.0
K=96.0
wi=np.zeros((3*H,3),dtype=np.float64)
wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
vo=np.zeros((4,H),dtype=np.float64)
bi[:H]=64.0
bi[H:2*H]=-64.0

# Boolean indicators: r is a threshold, and n=tanh(20*r) is 0 or 1.
for src in tr:
    j=ix[src]
    wi[j]=G*U[src]
    bi[j]=G*(b[src]-0.5)
    for k in np.flatnonzero(A[src]):
        wh[j,ix[int(k)]]=G*A[src,k]
    bh[2*H+j]=20.0

bi[2*H+started]=20.0
bi[first]=G*0.5
wh[first,started]=-G
bh[2*H+first]=20.0

# Signed eight-stage analogue delay.
wi[2*H+delay[0],2]=alpha
for j,k in zip(delay[1:],delay[:-1]):
    wh[2*H+j,k]=1.0

# First counter and pulse.
wh[2*H+countP,countP]=1.0
for src in groups["B"]:
    wh[2*H+countP,ix[src]]=eta
    wh[p,ix[src]]=K
wh[2*H+countP,p]=-25*eta
wh[p,countP]=K/eta
wh[p,p]=-25*K
bi[p]=-24.5*K
bh[2*H+p]=20.0

# Cascaded counter and pulse. Its pulse remains zero throughout T=256.
wh[2*H+countQ,countQ]=1.0
wh[2*H+countQ,p]=eta
wh[2*H+countQ,q]=-243*eta
wh[q,countQ]=K/eta
wh[q,p]=K
wh[q,q]=-243*K
bi[q]=-242.5*K
bh[2*H+q]=20.0

# Gated signed delay read.
bi[read]=-G*0.5
for group in ["A","B","C"]:
    for src in groups[group]:
        wh[read,ix[src]]=G
wh[2*H+read,delay[7]]=1.0

# Exact sample/hold update gates; candidates are small-scale signed signals.
for reg,trigger,signal in [(once,first,delay[0]),
                           (holdP,p,delay[7]),(holdQ,q,delay[1])]:
    bi[H+reg]=64.0
    wh[H+reg,trigger]=-128.0
    wh[2*H+reg,signal]=1.0

# Unscaled semantic output matrix.
vl=np.zeros((4,H),dtype=np.float64)
vl[0,p]=2
vl[0,holdQ]=-2
vl[1,delay[7]]=1
vl[1,p]=-1
vl[1,q]=-1
vl[1,holdQ]=-0.5
vl[1,once]=-0.5
for group,coef in [("B",-2),("C",2),("D",1)]:
    for src in groups[group]:
        vl[2,ix[src]]=coef
vl[2,read]=-2
vl[2,holdP]=1
vl[2,once]=1.5
vl[3,p]=-0.5
vl[3,once]=-0.5

# Linear compression from normalized source coordinates to semantic coordinates.
L=np.zeros((H,52))
for src,j in ix.items(): L[j,src]=1
L[first,15]=1
for j,sp,sn in zip(delay,[5,2,6,23,25,32,31,8],[20,34,11,24,19,27,14,28]):
    L[j,sp]=1; L[j,sn]=-1
for j,src in [(countP,46),(p,41),(countQ,30),(q,7)]: L[j,src]=1
for j,positives,negatives in [
    (read,[22],[4]), (once,[33,48],[47,21]),
    (holdP,[1,42],[38,0]), (holdQ,[50,43],[13,18])]:
    L[j,positives]=1
    L[j,negatives]=-1
assert np.array_equal(vl@L,V0), "Output decomposition must be an exact weight identity."
sc=np.ones(H)
sc[delay+[read,once,holdP,holdQ]]=alpha
sc[[countP,countQ]]=eta
vo=vl/sc[None,:]
out=dict(W_ih=wi,W_hh=wh,b_ih=bi,b_hh=bh,V=vo,c=c.copy())
for k,a in out.items():
    assert a.dtype==np.float64 and np.all(np.isfinite(a)) and np.max(np.abs(a))<=2**20
np.savez("/work/answer.npz",**out)
metadata=dict(transitions=tr,groups=groups,source_to_gru=ix,
              started=started,first=first,delay=delay,countP=countP,p=p,
              countQ=countQ,q=q,read=read,once=once,holdP=holdP,holdQ=holdQ,
              alpha=alpha,eta=eta)
with open("/work/design.json","w") as f: json.dump(metadata,f,indent=2)

E=0.021
counter_bound=256*eta**2*(25+E)**3/3
assert counter_bound<E
print("Exact output-matrix identity verified.")
print("Counter error bound:",counter_bound,"<",E)
print("Minimum pulse-gate logit magnitude:",K*(0.5-E))
print("Analogue y2 truncation bound:",10*alpha**2)
print("Maximum absolute submitted coefficient:",max(np.max(np.abs(a)) for a in out.values()))
print("Wrote /work/answer.npz; active units 0..33, zero units 34..48.")
