# WHY: Construct an algebraically exact merged head from weights, retaining every nonlinear unit.
import numpy as np
S=np.load('/work/source_weights.npz')
U=np.zeros((64,128),dtype=np.float64)
b=np.zeros(64,dtype=np.float64)
V=np.zeros((15,64),dtype=np.float64)
c=np.zeros(15,dtype=np.float64)
cursor=0
parts=[]
for name,k,offset in [('A',9,0),('B',6,9)]:
    u=S[name+'_fc1_w']; bias=S[name+'_fc1_b']
    v=S[name+'_fc2_w']; outbias=S[name+'_fc2_b']
    lin=(u.min(axis=1)>=0)&(bias>=0)
    idx=np.flatnonzero(~lin)
    n=len(idx)
    U[cursor:cursor+n]=u[idx]
    b[cursor:cursor+n]=bias[idx]
    V[offset:offset+k,cursor:cursor+n]=v[:,idx]
    cursor+=n
    M=v[:,lin]@u[lin]
    c[offset:offset+k]=outbias+v[:,lin]@bias[lin]
    parts.append((name,k,offset,M))
print('Preserved nonlinear units:',cursor)
for name,k,offset,M in parts:
    start=cursor
    for j in range(k):
        U[cursor]=M[j]
        U[cursor+1]=-M[j]
        V[offset+j,cursor]=1.0
        V[offset+j,cursor+1]=-1.0
        cursor+=2
    print(name,'affine pair units',start,'through',cursor-1,
          'largest affine coefficient',float(np.abs(M).max()))
print('Total used:',cursor,'unused:',64-cursor)
assert cursor==63
result=dict(fc1_w=U,fc1_b=b,fc2_w=V,fc2_b=c)
for name,a in result.items():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.abs(a).max()<=1e6
    print(name,a.shape,'max magnitude',float(np.abs(a).max()))
np.savez('/work/answer.npz',**result)

# Fixed synthetic images for an EXECUTE-only numerical sanity check; no fitting.
rng=np.random.default_rng(317)
images=np.empty((4,3,64,64),dtype=np.float64)
images[0]=0.0
images[1]=rng.uniform(-2,2,size=(3,64,64))
yy,xx=np.mgrid[:64,:64]
images[2,0]=2*np.sin(xx/8)
images[2,1]=2*np.cos(yy/9)
images[2,2]=2*np.sin((xx+yy)/13)
images[3]=rng.choice([-2.0,2.0],size=(3,64,64))
np.save('/work/sanity_images.npy',images)
