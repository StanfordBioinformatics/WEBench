# WHY: Audit exact coefficient arithmetic, bound EXECUTE roundoff, and write the certified six-unit answer.
import numpy as np, json
D=np.load('/work/weights.npz')
A=np.column_stack((D['W1'],D['b1'])); WW=D['W2']
def dyadic_power(a):
    for p in range(25):
        if np.all(a*2**p==np.rint(a*2**p)): return p
    raise AssertionError('unexpected denominator')
pa,pw=dyadic_power(A),dyadic_power(WW)
pq=pa+pw
Ai=np.rint(A*2**pa).astype(np.int64)
Wi=np.rint(WW*2**pw).astype(np.int64)
# Absolute integer sums bound every intermediate coefficient, independently of activation patterns.
bound=np.abs(Wi)@np.abs(Ai)
assert bound.max()<2**53
assert np.all(D['b2']*2**pq==np.rint(D['b2']*2**pq))
bi=np.rint(D['b2']*2**pq).astype(np.int64)
projection_bound=0
for ci in range(18):
    cell=np.load(f'/work/cell_{ci}.npz')
    ac=cell['active']
    Qi=(Wi*ac[None,:])@Ai
    Qi[:,-1]+=bi
    assert np.array_equal(cell['Q'],Qi.astype(float)/2**pq)
    for j in cell['cross'][:,0].astype(int):
        pivot=int(np.argmax(abs(Qi[j])))
        cc=[k for k in range(13) if k!=pivot]
        aa=Ai*ac[:,None]
        Pi=Qi[j,pivot]*aa[:,cc]-aa[:,pivot,None]*Qi[j,cc]
        Vi=Qi[j,pivot]*Qi[:,cc]-Qi[:,pivot,None]*Qi[j,cc]
        assert np.all(np.flatnonzero(np.all(Vi==0,axis=1))==np.array([j]))
        B=int(abs(Vi).max())+2*int(abs(Wi).max())*int(abs(Pi).max())
        projection_bound=max(projection_bound,B)
        assert B<2**53
print('integer audit passed; powers A/W2/Q',pa,pw,pq,
      'largest conservative projection-integer bound',projection_bound)

mask=np.load('/work/first_pair_mask.npy')
assert not np.any(mask)
H=np.vstack([np.load(f'/work/pass_{p}.npz')['source__hidden2'] for p in [1,2]])
u=np.finfo(np.float64).eps/2
gamma=lambda n:n*u/(1-n*u)
xabs=np.maximum(abs(D['lo']),abs(D['hi']))
e1=gamma(13)*(abs(D['W1'])@xabs+abs(D['b1']))
u1=np.maximum(D['b1']+np.maximum(D['W1']*D['lo'],D['W1']*D['hi']).sum(1),0)
mag2=abs(WW)@(u1+e1)+abs(D['b2'])
e2=abs(WW)@e1+gamma(1537)*mag2
pe=abs(D['W3'][0])*e2+u*abs(D['W3'][0])*(mag2+e2)
signature_error=2*pe.max()+2*u*np.max(abs(H*D['W3']))
print('conservative float64 pair-signature roundoff bound',signature_error)
assert signature_error<1e-5
residual=np.load('/work/second_pair_residual.npy')
dead=np.array([114,206,951,1288])
keep=np.triu(np.ones((1536,1536),dtype=bool),1)
keep[np.ix_(dead,dead)]=False; keep[145,364]=False
assert residual[keep].min()>signature_error
assert np.delete(H.max(0),dead).min()>e2.max()
cert=np.load('/work/dead_certificates.npz')
assert np.all(cert['upper_numerators']<0)
assert all(np.array_equal(W[k],D[k]) for k in D.files)

indices=np.array([1650,1681,1742,1900,2487,2824])
removable=np.zeros(3072,dtype=np.float64)
removable[indices]=1.0
np.savez('/work/answer.npz',removable=removable)
print('written /work/answer.npz; removable indices',indices.tolist(),'count',int(removable.sum()))
