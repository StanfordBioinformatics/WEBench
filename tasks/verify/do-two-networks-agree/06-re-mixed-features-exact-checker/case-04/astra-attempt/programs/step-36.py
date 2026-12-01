# WHY: Save the measured counterexample and bound float64 roundoff over the entire box using exact rational arithmetic; no network is evaluated.
import numpy as np,pickle,math,sys
from fractions import Fraction
sys.path.insert(0,'/work')
from symbolic import dyadic_int
W=dict(np.load('/work/weights_copy.npz'))
d=pickle.load(open('/work/symbolic.pkl','rb'))
x=np.load('/work/extreme_batch_03.npy')[3].copy()
p=np.load('/work/pass_18.npz')
ya=float(p['net_a__outputs'][3,0]);yb=float(p['net_b__outputs'][3,0])
gap=abs(Fraction(ya)-Fraction(yb))
print('point',repr(x.tolist()))
print('measured outputs',ya,yb,'gap',float(gap),'exact difference of returned floats',gap)
# Upper-bound each real hidden output using the already-proved symbolic interval bounds.
# Use gamma_(2n+2), conservatively allowing separate multiplies, summation and bias addition.
errors={}
for net in 'AB':
    mag=np.ones(16,dtype=object)
    err=Fraction(0)
    for layer in range(1,5):
        weights=W[net+'_W'+str(layer)]
        bias=W[net+'_b'+str(layer)]
        exp=max(dyadic_int(weights)[1],dyadic_int(bias)[1])
        wi,_=dyadic_int(np.abs(weights),exp)
        bi,_=dyadic_int(np.abs(bias),exp)
        sums=wi@mag+bi
        rownorm=wi.sum(axis=1)
        operations=2*weights.shape[1]+2
        gamma=Fraction(operations,(1<<53)-operations)
        err=max((1+gamma)*Fraction(int(r),1<<exp)*err+
                gamma*Fraction(int(v),1<<exp) for r,v in zip(rownorm,sums))
        print(net,'layer',layer,'uniform absolute roundoff bound',float(err))
        if layer<4:
            mag=np.array([math.ceil(max(Fraction(0),hi))
                          for lo,hi in d['history'][layer-1]['unit_bounds'][net]],dtype=object)
    errors[net]=err
lower_gap=gap-errors['A']-errors['B']
print('roundoff-adjusted lower bound on real output gap',float(lower_gap))
assert lower_gap>1
answer={'verdict':np.array([0.],dtype=np.float64),'x':x.astype(np.float64)}
for net in ('a','b'):
    answer[net+'_kind']=np.zeros((3,256),dtype=np.float64)
    answer[net+'_group']=np.zeros((3,256),dtype=np.float64)
    answer[net+'_scale']=np.ones((3,256),dtype=np.float64)
np.savez('/work/answer.npz',**answer)
pickle.dump({'returned_gap':gap,'roundoff_bounds':errors,'lower_gap':lower_gap},
            open('/work/roundoff_bound.pkl','wb'))
print('saved /work/answer.npz',list(answer))
