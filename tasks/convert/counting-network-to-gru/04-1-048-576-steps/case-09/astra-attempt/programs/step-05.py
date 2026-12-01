# WHY: Replace the digital encoding by saturated 0/1 endpoints, using only
# an analytic coordinate change and scalar floating-point identities.
import numpy as np, json
p='/work/answer.npz'
w={k:v.copy() for k,v in np.load(p).items()}
d=json.load(open('/work/design.json'))
H=46; digital=list(range(14))+list(range(26,42))
old_a=d['a']; old_A=np.arctanh(old_a)
w['W_hh'][:,digital]*=old_a
w['V'][:,digital]*=old_a
for i in digital:
    row=2*H+i
    w['W_hh'][row]=np.rint(w['W_hh'][row]*(32/old_A))
    w['b_hh'][row]=32.
    assert not np.any(w['W_ih'][row])
    assert w['b_ih'][row]==0.
np.savez(p,**w)
d['a']=1.; d['candidate_constant']=32.
json.dump(d,open('/work/design.json','w'),indent=2)
print('Scalar endpoint identity tanh(32):',np.tanh(32.))
print('All digital coefficients integral:',
      all(np.array_equal(w[k],np.rint(w[k])) for k in ['W_hh','b_ih','b_hh']))
rng=np.random.default_rng(20260118)
x=np.empty((8,4096,3))
x[:,:,:2]=2*rng.integers(0,2,size=(8,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
np.save('/work/test_random.npy',x)
print('Prepared public-law test inputs:',x.shape)
