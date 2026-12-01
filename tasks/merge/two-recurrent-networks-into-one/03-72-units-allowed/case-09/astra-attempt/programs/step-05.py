# WHY: Construct an analytic shared-core merge from weight-derived reachability, and generate public-law test inputs without running networks.
import numpy as np
from pathlib import Path
j=dict(np.load('/work/joint_linear.npz'))
U=j['U'][:,:16]
scale=0.001
F=U.T@j['F']@U
G=U.T@j['G']
b=U.T@j['b']
H=72
wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H)); V=np.zeros((8,H)); c=np.zeros(8)
# Constant r=1, z=0 implements a small-amplitude linear recurrence through tanh.
bi[0,:16]=40
bi[1,:16]=-40
wi[2,:16]=scale*G
wh[2,:16,:16]=F
bi[2,:16]=scale*b
offset=16; loffset=0
for k,p in enumerate(['A','B']):
    d=dict(np.load('/work/source_'+p+'.npz'))
    l=dict(np.load('/work/linear_'+p+'.npz'))
    lin=l['lin']; non=l['non']; m=len(non)
    sw=d['W_ih'].reshape(3,64,8); sh=d['W_hh'].reshape(3,64,64)
    sb=d['b_ih'].reshape(3,64); sc=d['b_hh'].reshape(3,64)
    inds=np.arange(offset,offset+m)
    D=U[loffset:loffset+len(lin)]/scale
    for g in range(3):
        wi[g,inds]=sw[g,non]
        bi[g,inds]=sb[g,non]; bh[g,inds]=sc[g,non]
        wh[g][np.ix_(inds,inds)]=sh[g][np.ix_(non,non)]
        wh[g][np.ix_(inds,np.arange(16))]=sh[g][np.ix_(non,lin)]@D
    V[4*k:4*k+4,:16]=d['V'][:,lin]@D
    V[4*k:4*k+4,inds]=d['V'][:,non]
    c[4*k:4*k+4]=d['c']
    offset+=m; loffset+=len(lin)
out=dict(W_ih=wi.reshape(216,8),W_hh=wh.reshape(216,72),b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
np.savez('/work/shared_linear.npz',**out)
np.savez('/work/answer.npz',**out)
print('Saved baseline; active units',offset,'largest entry',max(np.abs(v).max() for v in out.values()))

rng=np.random.default_rng(814223)
X=np.zeros((100,256,8))
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[i,t:min(t+length,256),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-a,a+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))*rng.choice([-1,1])/64
            ratio=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(t+length,256),6]=a
            X[i,t:min(t+length,256),7]=a*ratio
            t+=length
        else:
            t+=1
np.save('/work/inputs.npy',X)
for start in range(0,100,5):
    np.save('/work/inputs_%03d.npy'%start,X[start:start+5])
print('Generated 100 test sequences following the stated input law.')
