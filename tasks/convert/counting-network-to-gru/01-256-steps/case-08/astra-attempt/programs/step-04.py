# WHY: Construct the GRU from the normalized equations and analytic bounds.
# Also generate validation inputs, without running any network.
import numpy as np, json
s=np.load("/work/normalized.npz")
A,U,b,Vs=[s[k] for k in ["W","U","b","V"]]
H=41
K=128.0
analog_scale=2.0**-16
count_scale=2.0**-12
auto=np.array([5,7,8,9,14,21,25,29,30,31,32,37])
B=np.array([8,14,30,31])
AC=np.array([5,7,9,21,25,29,32,37])
p={
    "W_ih":np.zeros((3*H,3),dtype=np.float64),
    "W_hh":np.zeros((3*H,H),dtype=np.float64),
    "b_ih":np.zeros(3*H,dtype=np.float64),
    "b_hh":np.zeros(3*H,dtype=np.float64),
    "V":np.zeros((4,H),dtype=np.float64),
    "c":s["c"].copy(),
}
# Default: reset=1, update=0. Unused candidates remain identically zero.
p["b_ih"][:H]=80.0
p["b_ih"][H:2*H]=-80.0

# Each automaton preactivation is integral, with positive value exactly 1.
# Reset gates implement its threshold; tanh(40*r) writes the Boolean state.
for i in auto:
    p["W_ih"][i]=K*U[i]
    p["W_hh"][i,:40]=K*A[i]
    p["b_ih"][i]=K*(b[i]-0.5)
    p["b_hh"][2*H+i]=40.0
    assert set(np.flatnonzero(A[i])).issubset(set(auto)|{18})
    p["V"][:,i]=Vs[:,i]

# Permanent-one state and first-step pulse.
p["b_ih"][2*H+18]=40.0
p["W_hh"][39,18]=-K
p["b_ih"][39]=K/2
p["b_hh"][2*H+39]=40.0

# First counter: small tanh-linear state and a saturated carry flag.
p["W_hh"][2*H+6,6]=1.0
p["W_hh"][2*H+6,B]=count_scale
p["W_hh"][2*H+6,28]=-24*count_scale
p["W_hh"][28,:40]=K*A[28]
p["W_hh"][28,6]=K/count_scale
p["b_ih"][28]=K*(b[28]-0.5)
p["b_hh"][2*H+28]=40.0
p["V"][:,28]=Vs[:,28]

# Signed analogue delay: D0, D1, D2, D3 at indices 35, 0, 4, 3.
p["W_ih"][2*H+35,2]=analog_scale
for dest,src in [(0,35),(4,0),(3,4)]:
    p["W_hh"][2*H+dest,src]=1.0
p["V"][:,3]=np.array([0,1,-1,0])/analog_scale

# Gated fourth-lag read, enabled by automaton group A+C.
p["W_hh"][38,AC]=K
p["b_ih"][38]=-K/2
p["W_hh"][2*H+38,3]=1.0
p["V"][:,38]=np.array([0.5,1,0,0])/analog_scale

# Direct signed sample-and-hold registers.
# Unit 1 loads D2 on a previous carry; unit 10 loads D0 on the startup pulse.
for dest,src,trigger,coeff in [
    (1,4,28,[2,-2,0,0]),
    (10,35,39,[0,0,0,-1]),
]:
    p["W_hh"][H+dest,trigger]=-K
    p["b_ih"][H+dest]=K/2
    p["W_hh"][2*H+dest,src]=1.0
    p["V"][:,dest]=np.array(coeff)/analog_scale

# Second-counter carry and its register are zero throughout T<=256:
# at most floor(255/24)=10 first-counter carries, versus 250 needed.
active=sorted(set(auto)|{18,39,6,28,35,0,4,3,38,1,10})
for name,a in p.items():
    assert a.dtype==np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a))<=2**20
np.savez("/work/answer.npz",**p)
print("Active units:",active,"count",len(active))
print("Largest tensor entries:",{k:float(np.max(np.abs(v))) for k,v in p.items()})
with open("/work/design.json","w") as f:
    json.dump({"active":active,"analog_scale":analog_scale,
               "count_scale":count_scale,"K":K,
               "horizon":256,"counter_error_bound":0.0703125},f,indent=2)

rng=np.random.default_rng(712367)
for batch in range(2):
    x=np.empty((8,256,3),dtype=np.float64)
    x[:,:,:2]=2*rng.integers(0,2,size=(8,256,2))-1
    x[:,:,2]=(2*rng.integers(0,128,size=(8,256))-127)/128
    np.save(f"/work/random{batch}.npy",x)
# Domain-edge and structured sequences, generated without network evaluations.
x=np.empty((8,256,3),dtype=np.float64)
sign_pairs=np.array([[-1,-1],[-1,1],[1,-1],[1,1]],dtype=float)
for i in range(4):
    x[i,:,:2]=sign_pairs[i]
    x[i,:,2]=1.0 if i%2 else -1.0
for i in range(4,8):
    t=np.arange(256)
    x[i,:,:2]=sign_pairs[(t//(i-3))%4]
    x[i,:,2]=np.where(t%2,127/128,-127/128)
x[7,:,:2]=1.0
x[7,0,:2]=-1.0
np.save("/work/structured.npy",x)
print("Wrote fixed candidate and three validation batches.")
