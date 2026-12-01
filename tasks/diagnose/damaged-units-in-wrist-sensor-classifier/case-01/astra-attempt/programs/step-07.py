# WHY: Reconstruct a possible MT19937 initialization state from stored untouched weights via GF(2) linear algebra.
import numpy as np,time
o=np.load('/work/rng_observations.npz')
nextra=200
pos=np.r_[o['positions'],o['extra_positions'][:nextra]]
val=np.r_[o['values'],o['extra_values'][:nextra]]
N=19968;NW=312
S=np.zeros((624,32,NW),dtype=np.uint64)
ii=np.arange(N)
S.reshape(N,NW)[ii,ii//64]=np.left_shift(np.uint64(1),(ii%64).astype(np.uint64))
M=np.zeros((31+24*len(pos),NW+1),dtype=np.uint64)
# Every valid consecutive MT state obeys this inverse-twist relation.
q=S[623]^S[396]
for k in range(31):
    M[k,:NW]=S[0,k]
    if k==0:M[k,:NW]^=q[31]
    else:
        M[k,:NW]^=q[k-1]
        if (0x9908b0df>>(k-1))&1:M[k,:NW]^=q[31]
Abits=np.array([k for k in range(32) if (0x9908b0df>>k)&1])
b7=np.array([k for k in range(7,32) if (0x9d2c5680>>k)&1])
b15=np.array([k for k in range(15,32) if (0xefc60000>>k)&1])
def twist(S):
    for start in [0,227,454]:
        ix=np.arange(start,min(start+227,623))
        T=S[(ix+397)%624].copy()
        T[:,:30]^=S[ix+1,1:31]
        T[:,30]^=S[ix,31]
        T[:,Abits]^=S[ix+1,0][:,None,:]
        S[ix]=T
    T=S[396].copy()
    T[:30]^=S[0,1:31]
    T[30]^=S[623,31]
    T[Abits]^=S[0,0]
    S[623]=T
t=time.time()
for cycle in range(int(pos.max())//624+1):
    ids=np.flatnonzero(pos//624==cycle)
    if len(ids):
        T=S[pos[ids]%624].copy()
        T[:,:21]^=T[:,11:].copy()
        T[:,b7]^=T[:,b7-7].copy()
        T[:,b15]^=T[:,b15-15].copy()
        T[:,:14]^=T[:,18:].copy()
        rows=31+24*ids[:,None]+np.arange(24)[None,:]
        M[rows,:NW]=T[:,:24]
        M[rows,NW]=((val[ids,None]>>np.arange(24,dtype=np.uint32))&1).astype(np.uint64)
    twist(S)
np.save('/work/rng_matrix.npy',M)
print('Constraint matrix built',M.shape,'seconds',time.time()-t,flush=True)
base=31+24*len(o['positions'])
A=M[:base].copy()
rank=0;pivots=[]
for col in range(N):
    word=col//64;bit=np.uint64(1)<<np.uint64(col%64)
    inds=np.flatnonzero((A[rank:,word]&bit)!=0)+rank
    if not len(inds):continue
    p=inds[0]
    if p!=rank:A[[rank,p]]=A[[p,rank]]
    inds=inds[inds!=p]
    if p!=rank:
        # Original rank row was moved to p and had zero in this column.
        inds=inds[inds!=rank]
    if len(inds):A[inds,word:]^=A[rank,word:]
    pivots.append(col);rank+=1
    if rank%4000==0:print('rank',rank,'col',col,'elapsed',time.time()-t,flush=True)
print('Definite rank',rank,'inconsistent zero rows',np.sum(A[rank:,-1]!=0),'seconds',time.time()-t)
np.savez('/work/rng_echelon.npz',A=A[:rank],pivots=np.array(pivots),inconsistent=np.sum(A[rank:,-1]!=0))
