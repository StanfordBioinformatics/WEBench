# WHY: Build a merged GRU by an algebraic shared-subspace transformation, and generate lawful inputs solely for EXECUTE validation.
import numpy as np
D=np.load('/work/sources.npz')
S=np.load('/work/linear_structure.npz')
J=np.load('/work/shared_linear.npz')
H=48; d=J['F'].shape[0]; scale=0.01
out=dict(W_ih=np.zeros((3*H,8)),W_hh=np.zeros((3*H,H)),
         b_ih=np.zeros(3*H),b_hh=np.zeros(3*H),V=np.zeros((8,H)),c=np.zeros(8))
# Shared state q = scale * P.T * [h_A_linear; h_B_linear].
# Constant r=1, z=0 makes this a small-signal realization of F.
out['b_ih'][:d]=40.0
out['b_ih'][H:H+d]=-40.0
out['W_ih'][2*H:2*H+d]=scale*J['U']
out['W_hh'][2*H:2*H+d,:d]=J['F']
out['b_ih'][2*H:2*H+d]=scale*J['b']
offset=d; loff=0
for j,p in enumerate(['A','B']):
    N=S[p+'_N']; L=S[p+'_L']; m=len(N)
    P=J['P'][loff:loff+len(L)]/scale
    I=D[p+'_W_ih'].reshape(3,64,8)
    R=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64); bh=D[p+'_b_hh'].reshape(3,64)
    idx=np.arange(offset,offset+m)
    for g in range(3):
        rows=g*H+idx
        out['W_ih'][rows]=I[g,N]
        out['W_hh'][np.ix_(rows,np.arange(d))]=R[g][np.ix_(N,L)]@P
        out['W_hh'][np.ix_(rows,idx)]=R[g][np.ix_(N,N)]
        out['b_ih'][rows]=bi[g,N]
        out['b_hh'][rows]=bh[g,N]
    out['V'][j*4:(j+1)*4,:d]=D[p+'_V'][:,L]@P
    out['V'][j*4:(j+1)*4,idx]=D[p+'_V'][:,N]
    out['c'][j*4:(j+1)*4]=D[p+'_c']
    offset+=m; loff+=len(L)
np.savez('/work/answer.npz',**out)
np.savez('/work/shared16.npz',**out)
print('used units',offset,'maximum weight magnitude',max(np.max(np.abs(v)) for v in out.values()))
generator = '''
import numpy as np
def generate(n, seed, T=256):
    rng=np.random.default_rng(seed)
    x=np.zeros((n,T,8),dtype=np.float64)
    for i in range(n):
        for ch in range(3):
            t=0
            while t<T:
                length=int(rng.integers(8,49))
                x[i,t:min(t+length,T),ch]=rng.integers(-64,65)/64
                t+=length
        for ch in range(3,6):
            a=int(rng.integers(16,65))
            x[i,:,ch]=rng.integers(-a,a+1,size=T)/64
        t=0
        while t<T:
            if rng.random()<1/24:
                length=int(rng.integers(1,4))
                a=int(rng.integers(32,65))*(1 if rng.integers(2) else -1)/64
                kind=rng.random()
                b=a if kind<0.5 else (-a if kind<0.75 else 0)
                x[i,t:min(t+length,T),6]=a
                x[i,t:min(t+length,T),7]=b
                t+=length
            else:
                t+=1
    return x
'''
open('/work/input_law.py','w').write(generator)
exec(generator)
x=generate(5,20260531)
np.save('/work/probe1.npy',x)
print('validation input shape',x.shape)
