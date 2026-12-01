# WHY: Construct an algebraically equivalent head, up to a shared logit offset per source head, without fitting.
import numpy as np
S=np.load("/work/source.npz")
fw=np.zeros((60,128),dtype=np.float64)
fb=np.zeros(60,dtype=np.float64)
ow=np.zeros((15,60),dtype=np.float64)
ob=np.zeros(15,dtype=np.float64)
cursor=0
linear_blocks=[]

for name,offset,K in [("A",0,7),("B",7,8)]:
    U=S[name+"_fc1_w"]
    b=S[name+"_fc1_b"]
    V=S[name+"_fc2_w"]
    d=S[name+"_fc2_b"]
    active=np.all(U>=0,axis=1)&(b>=0)
    nonlinear=np.flatnonzero(~active)
    # Difference from the last logit; its submitted row will be identically zero.
    R=V[:-1]-V[-1:]
    rows=slice(offset,offset+K-1)
    n=len(nonlinear)
    fw[cursor:cursor+n]=U[nonlinear]
    fb[cursor:cursor+n]=b[nonlinear]
    ow[rows,cursor:cursor+n]=R[:,nonlinear]
    cursor+=n
    L=R[:,active]@U[active]
    ob[rows]=(d[:-1]-d[-1])+R[:,active]@b[active]
    linear_blocks.append((offset,L))
    print(name, "retained nonlinear:",n,"collapsed linear:",int(active.sum()))

for offset,L in linear_blocks:
    for j,v in enumerate(L):
        # relu(v.g) - relu(-v.g) = v.g for every real g.
        fw[cursor]=v
        fw[cursor+1]=-v
        ow[offset+j,cursor]=1.0
        ow[offset+j,cursor+1]=-1.0
        cursor+=2

assert cursor==59
arrays=dict(fc1_w=fw,fc1_b=fb,fc2_w=ow,fc2_b=ob)
for k,v in arrays.items():
    assert v.dtype==np.float64 and np.isfinite(v).all()
    assert np.max(np.abs(v))<=1e6
    print(k,v.shape,"maximum magnitude",float(np.max(np.abs(v))))
np.savez("/work/answer.npz",**arrays)

# Prepare fixed synthetic probes solely to verify the completed construction through EXECUTE.
rng=np.random.default_rng(7007)
probes=np.zeros((5,3,64,64),dtype=np.float64)
probes[1]=rng.integers(0,256,size=(3,64,64))/63.75-2.0
probes[2]=np.array([1.0,-0.5,0.25])[:,None,None]
r=np.linspace(-2.0,2.0,64)
probes[3,0]=r[None,:]
probes[3,1]=r[:,None]
probes[3,2]=(r[:,None]+r[None,:])/2
yy,xx=np.indices((64,64))
probes[4]=np.where(((xx//8+yy//8)%2)==0,-1.5,1.5)[None,:,:]
np.save("/work/probes.npy",probes)
print("Saved /work/answer.npz; 59 used units, one zero unit.")
