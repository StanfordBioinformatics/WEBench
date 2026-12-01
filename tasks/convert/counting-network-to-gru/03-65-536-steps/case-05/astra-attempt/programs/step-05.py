# WHY: Construct the GRU analytically from the normalized weight equations,
# and calculate domain-wide error bounds rather than running any network.
import numpy as np, json
a=np.load("/work/normalized_source.npz")
A,B,d,O,c=(a[k] for k in ("W","U","b","V","c"))
H=50
I=np.zeros((3*H,3),dtype=np.float64)
R=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
V=np.zeros((4,H),dtype=np.float64)
bi[:H]=80.0             # reset on by default
bi[H:2*H]=-80.0         # update off by default

auto=[0,1,3,8,9,11,12,15,19,21,28,29,31,41,49,50]
amap={s:j for j,s in enumerate(auto)}
Q1,F1,Q2,F2=16,17,18,19
delay=list(range(20,28))
G,F0,S0,S1,S2=28,29,30,31,32
K=80.0
ac=1e-4
aa=2.0**-18
L=1e6

def boolean_candidate(j):
    bh[2*H+j]=32.0

# Automaton: a saturated reset gate implements each ReLU's binary predicate.
# The source constant q4 equals the sum of automaton states at every time.
for j,s in enumerate(auto):
    I[j]=K*B[s]
    R[j,:16]=K*(A[s,auto]+A[s,4])
    bi[j]=K*(d[s]-.5)
    boolean_candidate(j)
    V[:,j]=O[:,s]

event1=np.zeros(H)
event1[:16]=A[25,auto]
event2=np.zeros(H)
event2[F1]=1.0
assert set(np.unique(event1)) <= {0.0,1.0}
for q,f,m,event in [(Q1,F1,77,event1),(Q2,F2,95,event2)]:
    # Increment only on an event. At m-1, the reset gate makes the next count 0.
    bi[q]=L*ac*(m-1.5)
    R[q,q]=-L
    bi[H+q]=K/2
    R[H+q]=-K*event
    R[2*H+q,q]=1
    bh[2*H+q]=ac
    # Carry occurs iff the previous count is m-1 and the event is present.
    bi[f]=-L*ac*(m-.5)
    R[f]=L*ac*event
    R[f,q]=L
    boolean_candidate(f)

# Small signed delay line replaces the source's positive/negative rails.
I[2*H+delay[0],2]=aa
for old,new in zip(delay[:-1],delay[1:]):
    R[2*H+new,old]=1.0

# Gated delayed readout.
bi[G]=-K/2
R[G,:16]=K*A[20,auto]
R[2*H+G,delay[7]]=1.0

# One-step initialization pulse, using the automaton's initial zero state.
bi[F0]=K/2
R[F0,:16]=-K
boolean_candidate(F0)

# Three exact-freeze sample-and-hold registers.
for reg,flag,src in [(S0,F0,delay[0]),(S1,F1,delay[7]),(S2,F2,delay[6])]:
    bi[H+reg]=K/2
    R[H+reg,flag]=-K
    R[2*H+reg,src]=1.0

V[0,F2]=1.0
V[1,F1]=.5
V[2,delay[7]]=1/aa
V[3,G]=1/aa
V[2,S0]=2/aa
V[1,S1]=1/aa
V[1,S2]=V[2,S2]=-2/aa

weights=dict(W_ih=I,W_hh=R,b_ih=bi,b_hh=bh,V=V,c=c.copy())
np.savez("/work/answer.npz",**weights)
mapping=dict(automaton=auto,Q1=Q1,F1=F1,Q2=Q2,F2=F2,
             delay=delay,G=G,F0=F0,S0=S0,S1=S1,S2=S2,
             counter_scale=ac,analogue_scale=aa)
with open("/work/design.json","w") as f: json.dump(mapping,f,indent=2)

# From 0 <= u-tanh(u) <= u^3/3, accumulated count error before reset:
for m in (77,95):
    n=m-1
    bound=ac**3/3*(n*(n+1)/2)**2
    margin=L*(ac/2-bound)
    print("modulus",m,"count error bound",bound,
          "minimum counter-gate margin",margin)
print("Analogue output truncation bounds:",
      np.array([0,25,28,9])*aa**2/3)
print("Maximum submitted magnitude:",max(np.max(np.abs(x)) for x in weights.values()))
print("Active units: 33; remaining 17 stay zero.")

# Generate lawful test inputs only; no network is run here.
rng=np.random.default_rng(4072026)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,size=(8,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
np.save("/work/random_inputs.npy",x)
