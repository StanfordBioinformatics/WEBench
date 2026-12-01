# WHY: Construct the GRU analytically from the normalized weights, and generate test inputs.
import numpy as np, json
s=np.load("/work/canonical.npz")
A,U,b,V0,c0=[s[k] for k in ("W","U","b","V","c")]
fsm=s["fsm"]
H=50
Wi=np.zeros((3*H,3),dtype=np.float64)
Wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
Vo=np.zeros((4,H),dtype=np.float64)
co=c0.copy()
# Default gates: r=1, z=0 exactly in the specified sigmoid evaluation.
bi[:H]=64.
bi[H:2*H]=-64.
Q,START,C1,C2,P1,P2=16,17,18,19,20,21
D=np.arange(22,30)
R0,R1,R2,G=30,31,32,33
eps=2.**-18
step=2.**-13
gain=2.**20
# Automaton: signed one-hot g=2*f-q.  Q is 0 initially, then exactly 1.
bi[2*H+Q]=32.
for k,i in enumerate(fsm):
    Wi[2*H+k]=64.*U[i]
    Wh[2*H+k,:16]=32.*A[i,fsm]
    Wh[2*H+k,Q]=64.*(A[i,4]+0.5*A[i,fsm].sum())
    bi[2*H+k]=64.*(b[i]-0.5)
    Vo[:,k]=0.5*V0[:,i]
Vo[:,Q]=0.5*V0[:,fsm].sum(axis=1)
# Startup pulse: 1 only at the first step.
bi[START]=64.
Wh[START,Q]=-128.
bh[2*H+START]=32.
# Linear forms for the counter drive and gated analogue readout.
event=np.zeros(H)
event[:16]=0.5*A[25,fsm]
event[Q]=0.5*A[25,fsm].sum()
read=np.zeros(H)
read[:16]=0.5*A[20,fsm]
read[Q]=0.5*A[20,fsm].sum()
def counter(ci,pi,modulus,drive):
    threshold=gain*step*(modulus-1.5)
    # Hold except on drive=1.
    Wh[H+ci]=-128.*drive
    bi[H+ci]=64.
    # Reset at the top count; otherwise add one scaled unit.
    Wh[ci,ci]=-gain
    bi[ci]=threshold
    Wh[2*H+ci,ci]=1.
    bh[2*H+ci]=step
    # Exact 0/1 pulse on (top count AND drive).
    Wh[pi]=256.*drive
    Wh[pi,ci]+=gain
    bi[pi]=-threshold-256.
    bh[2*H+pi]=32.
counter(C1,P1,77,event)
drive2=np.zeros(H)
drive2[P1]=1.
counter(C2,P2,95,drive2)
# Eight signed analogue delay cells.
Wi[2*H+D[0],2]=eps
for j in range(1,8):
    Wh[2*H+D[j],D[j-1]]=1.
# Three sample-and-hold registers, with exact z=1 on holding steps.
for reg,pulse,delay in [(R0,START,D[0]),(R1,P1,D[7]),(R2,P2,D[6])]:
    Wh[H+reg,pulse]=-128.
    bi[H+reg]=64.
    Wh[2*H+reg,delay]=1.
# Gated delay-eight readout.
Wh[G]=128.*read
bi[G]=-64.
Wh[2*H+G,D[7]]=1.
# Source output algebra after combining positive and negative analogue halves.
Vo[0,P2]=1.
Vo[1,P1]=0.5
Vo[1,R1]=1./eps
Vo[1,R2]=-2./eps
Vo[2,R0]=2./eps
Vo[2,D[7]]=1./eps
Vo[2,R2]=-2./eps
Vo[3,G]=1./eps
out=dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=Vo,c=co)
assert all(a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=2**20
           for a in out.values())
np.savez("/work/answer.npz",**out)
layout=dict(fsm=fsm.tolist(),Q=Q,START=START,C1=C1,C2=C2,P1=P1,P2=P2,
            D=D.tolist(),R0=R0,R1=R1,R2=R2,G=G,eps=eps,step=step)
json.dump(layout,open("/work/layout.json","w"),indent=2)
# Analytic counter bounds; no network evaluation.
for M in (77,95):
    j=M-1
    deficit=step**2*j*j*(j+1)*(j+1)/12
    margin=gain*step*(0.5-deficit)
    print("modulus",M,"count deficit bound",deficit,"minimum wrap gate margin",margin)
print("analogue output error bound (excluding rounding):",28*eps**2/3)
print("largest absolute tensor entry:",max(np.max(np.abs(a)) for a in out.values()))
rng=np.random.default_rng(20260604)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=rng.choice([-1.,1.],size=(8,4096,2))
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
for k,sgn in enumerate([(-1,-1),(-1,1),(1,-1),(1,1)]):
    x[k,:,:2]=sgn
x[4,:,:2]=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])[np.arange(4096)%4]
x[0,:,2]=np.where(np.arange(4096)%2,1.,-1.)
np.save("/work/test_inputs.npy",x)
print("Saved /work/answer.npz and 8 test sequences.")
