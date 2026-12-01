# WHY: Construct a 52-unit GRU by a weight-only shared-subspace transformation, and generate public-law inputs for EXECUTE.
import numpy as np
S=np.load('/work/sources.npz'); D=np.load('/work/linear_analysis.npz')
J=np.load('/work/reach_joint.npz')
U=J['U'][:,:16]; L=J['L']; G=J['G']
Ar=U.T@L@U; Gr=U.T@G
print('invariance residual',np.linalg.norm(L@U-U@Ar))
print('input residual',np.linalg.norm(G-U@Gr))
H=52; scale=0.01
I=np.zeros((3,H,8)); R=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H)); V=np.zeros((8,H))
bi[0,:16]=50; bi[1,:16]=-50
I[2,:16]=scale*Gr[:,:8]
bi[2,:16]=scale*Gr[:,8]
R[2,:16,:16]=Ar
offset=16; lo=0
for pi,p in enumerate(['A','B']):
    co=D[p+'_core']; li=D[p+'_lin']; nc=len(co); nl=len(li)
    inds=np.arange(offset,offset+nc); Up=U[lo:lo+nl]
    Ii=S[p+'_W_ih'].reshape(3,64,8); Ri=S[p+'_W_hh'].reshape(3,64,64)
    bii=S[p+'_b_ih'].reshape(3,64); bhi=S[p+'_b_hh'].reshape(3,64)
    for g in range(3):
        I[g,inds]=Ii[g,co]; bi[g,inds]=bii[g,co]; bh[g,inds]=bhi[g,co]
        R[g][np.ix_(inds,inds)]=Ri[g][np.ix_(co,co)]
        R[g][np.ix_(inds,np.arange(16))]=Ri[g][np.ix_(co,li)]@Up/scale
    V[pi*4:pi*4+4,inds]=S[p+'_V'][:,co]
    V[pi*4:pi*4+4,:16]=S[p+'_V'][:,li]@Up/scale
    offset+=nc; lo+=nl
out=dict(W_ih=I.reshape(156,8),W_hh=R.reshape(156,52),b_ih=bi.ravel(),
         b_hh=bh.ravel(),V=V,c=np.r_[S['A_c'],S['B_c']])
np.savez('/work/shared16.npz',**out)
np.savez('/work/answer.npz',**out)
print('maximum weight',max(np.max(abs(v)) for v in out.values()))
rng=np.random.default_rng(80517)
X=np.zeros((64,256,8))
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
            b=a*rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(t+length,256),6]=a
            X[i,t:min(t+length,256),7]=b
            t+=length
        else:
            t+=1
np.save('/work/inputs64.npy',X)
np.save('/work/inputs5.npy',X[:5])
np.save('/work/shared_basis.npy',U)
print('saved candidate and test inputs')
