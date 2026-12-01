# WHY: Construct a weight-only invariant-subspace reduction and generate test inputs without running networks.
import numpy as np
import scipy.linalg as la
from pathlib import Path
D=np.load('/work/sources.npz'); L=np.load('/work/linear_parts.npz')
H=72; scale=1e-3
out={'W_ih':np.zeros((3*H,8)), 'W_hh':np.zeros((3*H,H)),
     'b_ih':np.zeros(3*H), 'b_hh':np.zeros(3*H),
     'V':np.zeros((8,H)), 'c':np.r_[D['A_c'],D['B_c']]}
I=out['W_ih'].reshape(3,H,8); R=out['W_hh'].reshape(3,H,H)
bi=out['b_ih'].reshape(3,H); bh=out['b_hh'].reshape(3,H)
meta={}; start=0
for si,s in enumerate(['A','B']):
    lin=L[s+'_lin']; non=L[s+'_non']
    F=L[s+'_F']; G=L[s+'_G']; d=L[s+'_d']
    U=np.column_stack([G,d])
    P=la.solve_discrete_lyapunov(F,U@U.T)
    ev,Q=la.eigh((P+P.T)/2)
    Q=Q[:,-16:]
    print(s, 'Gramian eigenvalues:',ev[::-1])
    print(s,'subspace residuals', 'input',la.norm(U-Q@(Q.T@U)),
          'invariance',la.norm(F@Q-Q@(Q.T@F@Q)))
    nr=np.arange(start,start+16); nn=np.arange(start+16,start+16+len(non))
    start+=16+len(non)
    Fr=Q.T@F@Q; Gr=Q.T@G; dr=Q.T@d
    # Saturated constant gates make this block a small-amplitude tanh linear recurrence.
    bi[0,nr]=50.; bi[1,nr]=-50.
    I[2,nr]=scale*Gr
    R[2][np.ix_(nr,nr)]=Fr
    bi[2,nr]=scale*dr
    srcI=D[s+'_W_ih'].reshape(3,64,8); srcR=D[s+'_W_hh'].reshape(3,64,64)
    srcbi=D[s+'_b_ih'].reshape(3,64); srcbh=D[s+'_b_hh'].reshape(3,64)
    for g in range(3):
        I[g,nn]=srcI[g,non]
        R[g][np.ix_(nn,nn)]=srcR[g][np.ix_(non,non)]
        R[g][np.ix_(nn,nr)]=srcR[g][np.ix_(non,lin)]@Q/scale
        bi[g,nn]=srcbi[g,non]; bh[g,nn]=srcbh[g,non]
    oo=np.arange(4*si,4*si+4)
    out['V'][np.ix_(oo,nr)]=D[s+'_V'][:,lin]@Q/scale
    out['V'][np.ix_(oo,nn)]=D[s+'_V'][:,non]
    meta[s+'_Q']=Q; meta[s+'_nr']=nr; meta[s+'_nn']=nn
np.savez('/work/reduced61.npz',**out)
np.savez('/work/answer.npz',**out)
np.savez('/work/reduction_meta.npz',**meta,scale=scale)
print('active units',start,'maximum parameter',max(np.max(np.abs(v)) for v in out.values()))
# Independent public-law input sequences, used only through EXECUTE.
rng=np.random.default_rng(601728)
N,T=100,256
X=np.zeros((N,T,8),dtype=np.float64)
for i in range(N):
    for ch in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49))
            X[i,t:min(t+length,T),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-amp,amp+1,size=T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4)); end=min(t+length,T)
            amp=int(rng.integers(32,65))*int(rng.choice([-1,1]))/64
            corr=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:end,6]=amp; X[i,t:end,7]=corr*amp
            t=end
        else:
            t+=1
np.save('/work/test_inputs.npy',X)
for j in range(20):
    np.save(f'/work/test_{j:02d}.npy',X[j*5:(j+1)*5])
print('candidate and 100 input sequences saved')
