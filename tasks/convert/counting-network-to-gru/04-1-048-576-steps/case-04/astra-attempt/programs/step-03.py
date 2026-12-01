# WHY: Construct GRU weights directly from the recovered equations and the stated binary-counter mechanism; no behavior-based fitting.
import numpy as np, json
D=np.load("/work/normalized.npz")
A,U,b,V,c=[D[k] for k in ["W","U","b","V","c"]]
auto=D["auto"].astype(int)
H=50; K=128.; B=64.; eps=2.**-18
Wi=np.zeros((3*H,3),dtype=np.float64)
Wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
Vo=np.zeros((4,H),dtype=np.float64)
bi[:H]=K           # reset gates default to exactly one
bi[H:2*H]=-K       # update gates default to exactly zero
amap={int(src):i for i,src in enumerate(auto)}
bits1=list(range(20,26)); p1=26
bits2=list(range(27,35)); p2=35
clock=36; pulse=37
delay=list(range(38,42)); read=42
hold0=43; hold1=44; hold2=45

# Source automaton cells are Boolean; threshold their integer preactivations.
for src,i in amap.items():
    Wi[i]=K*U[src]
    bi[i]=K*(b[src]-.5)
    for sj in np.flatnonzero(A[src]):
        if int(sj) in amap:
            Wh[i,amap[int(sj)]]=K*A[src,sj]
        else:
            assert sj==37
            Wh[i,clock]=K*A[src,sj]
    bh[2*H+i]=B
    Vo[:,i]=V[:,src]

# Constant and first-step pulse, both exactly binary from zero initialization.
bi[2*H+clock]=B
bi[2*H+pulse]=B
Wh[2*H+pulse,clock]=-B

inc1=np.zeros(H)
for src,i in amap.items():
    inc1[i]=A[6,src]
assert set(inc1).issubset({0.,1.})
inc2=np.zeros(H); inc2[p1]=1.

def make_counter(indices, carry, modulus, inc):
    n=len(indices); offset=2**n-modulus
    # Logical bit v_j = offset_bit + (1-2*offset_bit)*h_j.
    ob=np.array([(offset>>j)&1 for j in range(n)], dtype=np.float64)
    sign=1.-2.*ob
    for j,idx in enumerate(indices):
        if ob[j]==0:
            # Flip iff increment=1 and all lower logical bits are one.
            w=inc.copy()
            for k in range(j): w[indices[k]]+=sign[k]
            const=ob[:j].sum()-j
        else:
            # Same condition, except do not flip at all-ones overflow.
            m=n-j
            w=m*inc
            for k in range(j): w[indices[k]]+=m*sign[k]
            for k in range(j,n): w[indices[k]]-=sign[k]
            const=m*(ob[:j].sum()-j)-ob[j:].sum()
        # Above score is >=1 iff flip, otherwise <=0.
        Wh[H+idx]=-K*w
        bi[H+idx]=K*(.5-const)
        bi[2*H+idx]=B
        Wh[2*H+idx,idx]=-B
    # Carry is increment AND every logical bit.
    w=inc.copy()
    for k,idx in enumerate(indices): w[idx]+=sign[k]
    Wh[carry]=K*w
    bi[carry]=K*(ob.sum()-n-.5)
    bh[2*H+carry]=B
    return {"modulus":modulus,"offset":offset,"bits":indices,"carry":carry}

counter1=make_counter(bits1,p1,46,inc1)
counter2=make_counter(bits2,p2,196,inc2)
Vo[:,p1]=V[:,6]; Vo[:,p2]=V[:,33]

# Signed analogue delay, replacing paired positive/negative ReLU channels.
Wi[2*H+delay[0],2]=eps
for j in range(1,4):
    Wh[2*H+delay[j],delay[j-1]]=1.
Vo[:,delay[3]]=V[:,5]/eps
assert np.array_equal(V[:,16],-V[:,5])

# Automaton-gated read of the fourth delayed sample.
bi[read]=-K/2
for src,i in amap.items():
    Wh[read,i]=K*A[17,src]
Wh[2*H+read,delay[3]]=1.
Vo[:,read]=V[:,17]/eps
assert np.array_equal(V[:,42],-V[:,17])

# Exact-hold update gates: load when trigger=1, otherwise preserve hidden state.
for idx,trigger,from_delay,srcout in [
    (hold0,pulse,delay[0],24),
    (hold1,p1,delay[1],9),
    (hold2,p2,delay[1],3)]:
    bi[H+idx]=K/2
    Wh[H+idx,trigger]=-K
    Wh[2*H+idx,from_delay]=1.
    Vo[:,idx]=V[:,srcout]/eps

out=dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=Vo,c=c.copy())
for name,x in out.items():
    assert x.dtype==np.float64 and np.all(np.isfinite(x))
    assert np.max(np.abs(x))<=2**20
np.savez("/work/answer.npz",**out)
meta=dict(automaton=amap,counter1=counter1,counter2=counter2,clock=clock,
          pulse=pulse,delay=delay,read=read,holds=[hold0,hold1,hold2],
          epsilon=eps,unused=[46,47,48,49])
with open("/work/design.json","w") as f: json.dump(meta,f,indent=2)
# Uniform real-arithmetic tanh error bounds: |tanh(u)-u| <= |u|^3/3.
path_lengths=np.array([4,5,2,3,3])
out_coefficients=np.stack([V[:,5],V[:,17],V[:,24],V[:,9],V[:,3]],axis=1)
bounds=np.abs(out_coefficients)@path_lengths*(eps**2/3)
print(json.dumps(meta,indent=2))
print("Tanh-only uniform output error bounds:",bounds)
print("Maximum submitted weight:",max(np.max(np.abs(x)) for x in out.values()))
