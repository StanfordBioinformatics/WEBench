# WHY: Construct the GRU analytically from the recovered source mechanisms, and
# certify counter threshold margins and analogue approximation bounds.
import numpy as np, json
d = np.load("/work/normalized.npz")
A,B,b,C = (d[k] for k in ("W","U","b","V"))
H=45
K=128.0
L=float(2**20)
s=2.0**-13
a=2.0**-16
wi=np.zeros((3*H,3),dtype=np.float64)
wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
out=np.zeros((4,H),dtype=np.float64)
bi[:H]=K
bi[H:2*H]=-K
auto=np.flatnonzero(np.any(B[:,:2]!=0,axis=1))
mp={int(j):i for i,j in enumerate(auto)}
const,once,q1,p1,q2,p2,d0,d1,d2,read,hold0,hold1,hold2=range(16,29)

# A one-hot automaton transition is 1 precisely when its ReLU affine argument is 1.
for src,i in mp.items():
    wi[i]=K*B[src]
    bi[i]=K*(b[src]-.5)
    for prev in np.flatnonzero(A[src]):
        dest=const if prev==12 else mp[int(prev)]
        wh[i,dest]=K*A[src,prev]
    bh[2*H+i]=24.0
    out[:,i]=C[:,src]

# Constant state and the first-step pulse.
bi[2*H+const]=24.0
bi[once]=K*.5
wh[once,const]=-K
bh[2*H+once]=24.0

events1={mp[int(j)]:float(A[41,j]) for j in auto if A[41,j]!=0}
events2={p1:1.0}

def counter(q,p,period,events):
    # Hold between increments; at count period-1 reset exactly to zero.
    bi[q]=L*s*(period-1.5)
    wh[q,q]=-L
    bi[H+q]=K*.5
    for j,v in events.items():
        wh[H+q,j]=-K*v
    wh[2*H+q,q]=1.0
    bh[2*H+q]=s
    # Overflow iff an increment is requested at count period-1.
    bi[p]=-L*s*(period+.5)
    wh[p,q]=L
    for j,v in events.items():
        wh[p,j]=2*L*s*v
    bh[2*H+p]=24.0

counter(q1,p1,85,events1)
counter(q2,p2,109,events2)

# Signed analogue delay, gated read, and native sample-and-hold registers.
wi[2*H+d0,2]=a
wh[2*H+d1,d0]=1
wh[2*H+d2,d1]=1
bi[read]=-K*.5
for src in auto:
    if A[4,src]:
        wh[read,mp[int(src)]]=K*A[4,src]
wh[2*H+read,d2]=1

for h,trigger,data in ((hold0,once,d0),(hold1,p1,d1),(hold2,p2,d1)):
    bi[H+h]=K*.5
    wh[H+h,trigger]=-K
    wh[2*H+h,data]=1

# Algebraic readout after merging positive/negative analogue pairs.
for h,src in ((p1,32),(p2,8)):
    out[:,h]=C[:,src]
for h,src in ((d2,3),(read,4),(hold0,24),(hold1,0),(hold2,15)):
    out[:,h]=C[:,src]/a
for pos,neg in ((3,2),(4,13),(24,27),(28,7),(0,36),(25,39),(15,20),(30,19)):
    assert np.array_equal(C[:,pos],-C[:,neg])
assert np.array_equal(C[:,24],C[:,28])
assert np.array_equal(C[:,0],C[:,25])
assert np.array_equal(C[:,15],C[:,30])

ans=dict(W_ih=wi,W_hh=wh,b_ih=bi,b_hh=bh,V=out,c=d["c"].copy())
assert all(np.isfinite(v).all() and np.max(np.abs(v))<=L for v in ans.values())
np.savez("/work/answer.npz",**ans)
mapping=dict(automaton=mp,constant=const,once_pulse=once,
             counter1=q1,pulse1=p1,counter2=q2,pulse2=p2,
             delay0=d0,delay1=d1,delay2=d2,gated_read=read,
             hold_once=hold0,hold_counter1=hold1,hold_counter2=hold2,
             analogue_scale=a,counter_scale=s)
with open("/work/design.json","w") as f: json.dump(mapping,f,indent=2)

# For k increments since reset, tanh(u)>=u-u^3/3 gives
# 0 <= k-q/s <= s^2*k^2*(k+1)^2/12.
for period in (85,109):
    k=period-1
    deficit=s*s*k*k*(k+1)*(k+1)/12
    margin=L*s*(.5-deficit)
    print("period",period,"worst count deficit",deficit,
          "minimum switching logit magnitude",margin)
    assert margin>40
error_bounds=a*a*np.array([13/3,2.5,.5,5/3])
print("Analogue error bounds before rounding:",error_bounds)
print("Largest tensor magnitudes:",{k:float(np.max(np.abs(v))) for k,v in ans.items()})
print("Active units:",29)
