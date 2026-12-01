# WHY: Construct the stated analytic 30+16-unit merge, and generate independent legal inputs for EXECUTE validation.
import numpy as np
D=np.load('/work/sources.npz')
L=np.load('/work/linear_operators.npz')
S=np.load('/work/shared_subspace.npz')
Q=S['Q'][:,:16]
scale=0.01
H=48
X=np.zeros((3,H,8),dtype=np.float64)
R=np.zeros((3,H,H),dtype=np.float64)
bi=np.zeros((3,H),dtype=np.float64)
bh=np.zeros((3,H),dtype=np.float64)
V=np.zeros((8,H),dtype=np.float64)
c=np.r_[D['A_c'],D['B_c']]
for j,p in enumerate(['A','B']):
    nl=L[p+'_nl'];lin=L[p+'_lin']
    ni=np.arange(15*j,15*(j+1))
    Qi=Q[49*j:49*(j+1)]
    xx=D[p+'_W_ih'].reshape(3,64,8)
    rr=D[p+'_W_hh'].reshape(3,64,64)
    for g in range(3):
        X[g,ni]=xx[g,nl]
        R[g][np.ix_(ni,ni)]=rr[g][np.ix_(nl,nl)]
        R[g][np.ix_(ni,np.arange(30,46))]=rr[g][np.ix_(nl,lin)]@Qi/scale
    bi[:,ni]=D[p+'_b_ih'].reshape(3,64)[:,nl]
    bh[:,ni]=D[p+'_b_hh'].reshape(3,64)[:,nl]
    V[4*j:4*(j+1),ni]=D[p+'_V'][:,nl]
    V[4*j:4*(j+1),30:46]=D[p+'_V'][:,lin]@Qi/scale
X[2,30:46]=scale*Q.T@S['U']
R[2,30:46,30:46]=Q.T@S['M']@Q
bi[2,30:46]=scale*Q.T@S['d']
bi[0,30:46]=80
bi[1,30:46]=-80
out=dict(W_ih=X.reshape(144,8),W_hh=R.reshape(144,48),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
np.savez('/work/answer.npz',**out)
np.savez('/work/merge_linear.npz',**out)
print('saved analytic candidate, max weight',max(np.max(np.abs(v)) for v in out.values()))

rng=np.random.default_rng(184729)
N,T=80,256
inputs=np.zeros((N,T,8),dtype=np.float64)
for i in range(N):
    for ch in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49))
            inputs[i,t:min(T,t+length),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        inputs[i,:,ch]=rng.integers(-amp,amp+1,size=T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            amp=int(rng.integers(32,65))*int(rng.choice([-1,1]))/64
            mult=int(rng.choice([1,-1,0],p=[.5,.25,.25]))
            inputs[i,t:min(T,t+length),6]=amp
            inputs[i,t:min(T,t+length),7]=mult*amp
            t+=length
        else:
            t+=1
np.save('/work/validation_inputs.npy',inputs)
for i in range(16):
    np.save(f'/work/inputs_{i:02d}.npy',inputs[5*i:5*(i+1)])
print('saved 80 validation sequences in batches of 5')
