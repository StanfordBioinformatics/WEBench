# WHY: Construct three candidates by weight-only state-space transformations, and generate inputs solely for later EXECUTE validation.
import numpy as np
import scipy.linalg as la
S=np.load('/work/sources.npz')
D={p:dict(np.load('/work/structure_'+p+'.npz')) for p in ['A','B']}
J=dict(np.load('/work/linear_combined.npz'))
ev,Q=la.eigh((J['P']+J['P'].T)/2)
Q=Q[:,-16:]
M,B=J['M'],J['B']
print('reachable subspace residuals',
      np.linalg.norm(M@Q-Q@(Q.T@M@Q)),
      np.linalg.norm(B-Q@(Q.T@B)))
QA,QB=Q[:50],Q[50:]
T_BA=QB@la.pinv(QA)
T_AB=QA@la.pinv(QB)
print('linear state map norms',np.linalg.norm(T_BA,2),np.linalg.norm(T_AB,2))
print('map input residuals',
      np.linalg.norm(D['B']['U']-T_BA@D['A']['U']),
      np.linalg.norm(D['A']['U']-T_AB@D['B']['U']))
def empty():
    return dict(W_ih=np.zeros((240,8)),W_hh=np.zeros((240,80)),
                b_ih=np.zeros(240),b_hh=np.zeros(240),V=np.zeros((8,80)),c=np.r_[S['A_c'],S['B_c']])
# Design 1: a small-amplitude realization of the common linear subsystem.
a=empty()
s=.01
a['b_ih'][:16]=40
a['b_ih'][80:96]=-40
a['W_ih'][160:176]=s*(Q.T@B[:,:8])
a['b_ih'][160:176]=s*(Q.T@B[:,8])
a['W_hh'][160:176,:16]=Q.T@M@Q
off=16
for p,Qp,out in [('A',QA,0),('B',QB,4)]:
    L,N=D[p]['L'],D[p]['N']
    ids=np.arange(off,off+len(N))
    for g in range(3):
        src=64*g+N; dst=80*g+ids
        a['W_ih'][dst]=S[p+'_W_ih'][src]
        a['b_ih'][dst]=S[p+'_b_ih'][src]
        a['b_hh'][dst]=S[p+'_b_hh'][src]
        a['W_hh'][np.ix_(dst,np.arange(16))]=S[p+'_W_hh'][np.ix_(src,L)]@Qp/s
        a['W_hh'][np.ix_(dst,ids)]=S[p+'_W_hh'][np.ix_(src,N)]
    a['V'][out:out+4,:16]=S[p+'_V'][:,L]@Qp/s
    a['V'][out:out+4,ids]=S[p+'_V'][:,N]
    off+=len(N)
np.savez('/work/shared_linear.npz',**a)
# Designs 2 and 3: preserve all 64 units of one source exactly.
for keep,other,T in [('A','B',T_BA),('B','A',T_AB)]:
    a=empty()
    outk=0 if keep=='A' else 4
    outo=0 if other=='A' else 4
    Lk=D[keep]['L']; Lo=D[other]['L']; No=D[other]['N']
    for g in range(3):
        a['W_ih'][80*g:80*g+64]=S[keep+'_W_ih'][64*g:64*g+64]
        a['W_hh'][80*g:80*g+64,:64]=S[keep+'_W_hh'][64*g:64*g+64]
        a['b_ih'][80*g:80*g+64]=S[keep+'_b_ih'][64*g:64*g+64]
        a['b_hh'][80*g:80*g+64]=S[keep+'_b_hh'][64*g:64*g+64]
    a['V'][outk:outk+4,:64]=S[keep+'_V']
    ids=np.arange(64,64+len(No))
    for g in range(3):
        src=64*g+No; dst=80*g+ids
        a['W_ih'][dst]=S[other+'_W_ih'][src]
        a['b_ih'][dst]=S[other+'_b_ih'][src]
        a['b_hh'][dst]=S[other+'_b_hh'][src]
        a['W_hh'][np.ix_(dst,Lk)]=S[other+'_W_hh'][np.ix_(src,Lo)]@T
        a['W_hh'][np.ix_(dst,ids)]=S[other+'_W_hh'][np.ix_(src,No)]
    a['V'][outo:outo+4,Lk]=S[other+'_V'][:,Lo]@T
    a['V'][outo:outo+4,ids]=S[other+'_V'][:,No]
    np.savez('/work/keep_'+keep+'.npz',**a)
np.savez('/work/reduction.npz',Q=Q,T_BA=T_BA,T_AB=T_AB)
# Generate public-law inputs; do not evaluate any network here.
rng=np.random.default_rng(502719)
X=np.zeros((128,256,8),dtype=np.float64)
pulse_values=np.r_[np.arange(-64,-31),np.arange(32,65)]
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[i,t:min(256,t+length),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-amp,amp+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4)); amp=rng.choice(pulse_values)/64
            partner=rng.choice([amp,-amp,0.],p=[.5,.25,.25])
            X[i,t:min(t+length,256),6]=amp
            X[i,t:min(t+length,256),7]=partner
            t+=length
        else:
            t+=1
np.save('/work/validation_inputs.npy',X)
np.save('/work/probe_inputs.npy',X[:3])
for f in ['shared_linear','keep_A','keep_B']:
    z=np.load('/work/'+f+'.npz')
    print(f,'max weight',max(np.max(np.abs(z[k])) for k in z.files))
