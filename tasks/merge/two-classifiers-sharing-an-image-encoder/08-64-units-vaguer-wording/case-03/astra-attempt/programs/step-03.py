# WHY: Construct an algebraically equivalent prediction head from weights alone.
import numpy as np
import json

F=np.zeros((64,128),dtype=np.float64)
b=np.zeros(64,dtype=np.float64)
G=np.zeros((15,64),dtype=np.float64)
c=np.zeros(15,dtype=np.float64)
cursor=0
records=[]

for X,offset,K in [("A",0,7),("B",7,8)]:
    U=np.asarray(W[X+"_fc1_w"],dtype=np.float64)
    ub=np.asarray(W[X+"_fc1_b"],dtype=np.float64)
    V=np.asarray(W[X+"_fc2_w"],dtype=np.float64)
    vb=np.asarray(W[X+"_fc2_b"],dtype=np.float64)
    linear=np.all(U>=0,axis=1)&(ub>=0)
    nonlinear=~linear
    ids=np.flatnonzero(nonlinear)
    print(X,"linear units:",int(linear.sum()),"nonlinear indices:",ids.tolist())

    # Subtract source row 0 from every row; this preserves the per-head argmax.
    D=V-V[0:1,:]
    dc=vb-vb[0]
    L=D[:,linear]@U[linear]
    d=dc+D[:,linear]@ub[linear]

    n=len(ids)
    F[cursor:cursor+n]=U[ids]
    b[cursor:cursor+n]=ub[ids]
    G[offset:offset+K,cursor:cursor+n]=D[:,ids]
    nonlinear_start=cursor
    cursor+=n

    # For each nonreference row, relu(Lg)-relu(-Lg)=Lg.
    for j in range(1,K):
        F[cursor]=L[j]
        F[cursor+1]=-L[j]
        G[offset+j,cursor]=1.
        G[offset+j,cursor+1]=-1.
        cursor+=2
    c[offset:offset+K]=d

    # Weight-only symbolic reconstruction checks; no inputs or activations.
    recovered=np.zeros_like(L)
    pair_start=nonlinear_start+n
    for j in range(1,K):
        t=pair_start+2*(j-1)
        assert np.array_equal(F[t],-F[t+1])
        recovered[j]=F[t]
    assert np.array_equal(recovered,L)
    assert np.array_equal(G[offset:offset+K,nonlinear_start:nonlinear_start+n],D[:,ids])
    assert np.array_equal(c[offset:offset+K],d)
    records.append({"head":X,"nonlinear_indices":ids.tolist(),
                    "linear_count":int(linear.sum()),"reference_row":0})

assert cursor==62
arrays=dict(fc1_w=F,fc1_b=b,fc2_w=G,fc2_b=c)
for name,T in arrays.items():
    assert T.dtype==np.float64 and np.isfinite(T).all()
    assert np.max(np.abs(T))<=1e6
    print(name,T.shape,"max magnitude",float(np.max(np.abs(T))))
np.savez("/work/answer.npz",**arrays)
with open("/work/design.json","w") as f:
    json.dump({"used_units":cursor,"heads":records,
               "identity":"relu(z)-relu(-z)=z; logits relative to source row 0"},f,indent=2)

# Create fixed synthetic smoke-test images; they are not used to choose weights.
rng=np.random.default_rng(2026)
images=np.zeros((5,3,64,64),dtype=np.float32)
images[1]=rng.uniform(-2,2,size=(3,64,64))
r=np.linspace(-2,2,64,dtype=np.float32)
images[2]=np.broadcast_to(r[None,None,:],(3,64,64))
images[3]=np.broadcast_to(r[None,:,None],(3,64,64))
images[4,0]=2
images[4,1]=-1
images[4,2]=-2
np.save("/work/smoke_images.npy",images)
print("Saved /work/answer.npz; 62 active slots and 2 zero slots.")
