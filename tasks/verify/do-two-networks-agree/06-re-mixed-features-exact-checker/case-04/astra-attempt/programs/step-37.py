# WHY: Refine the exact whole-box roundoff bound per unit, then save the counterexample; this is interval/error analysis, not a forward evaluation.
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
errors={}
for net in 'AB':
    mag=np.ones(16,dtype=object)
    error_num=np.zeros(16,dtype=object)
    error_den=1
    for layer in range(1,5):
        weights=W[net+'_W'+str(layer)]
        bias=W[net+'_b'+str(layer)]
        exp=max(dyadic_int(weights)[1],dyadic_int(bias)[1])
        wi,_=dyadic_int(np.abs(weights),exp)
        bi,_=dyadic_int(np.abs(bias),exp)
        magnitude_num=wi@mag+bi
        propagated_num=wi@error_num
        operations=2*weights.shape[1]+2
        error_num=(1<<53)*propagated_num+operations*magnitude_num*error_den
        error_den=(1<<exp)*error_den*((1<<53)-operations)
        print(net,'layer',layer,'maximum per-unit error bound',
              float(Fraction(int(max(error_num)),error_den)))
        if layer<4:
            mag=np.array([math.ceil(max(Fraction(0),hi))
                          for lo,hi in d['history'][layer-1]['unit_bounds'][net]],dtype=object)
    errors[net]=Fraction(int(error_num[0]),error_den)
lower_gap=gap-errors['A']-errors['B']
print('returned gap',float(gap))
print('exact-rational roundoff-adjusted lower bound',float(lower_gap))
assert lower_gap>1
answer={'verdict':np.array([0.],dtype=np.float64),'x':x.astype(np.float64)}
for net in ('a','b'):
    answer[net+'_kind']=np.zeros((3,256),dtype=np.float64)
    answer[net+'_group']=np.zeros((3,256),dtype=np.float64)
    answer[net+'_scale']=np.ones((3,256),dtype=np.float64)
np.savez('/work/answer.npz',**answer)
pickle.dump({'returned_gap':gap,'roundoff_bounds':errors,'lower_gap':lower_gap},
            open('/work/roundoff_bound.pkl','wb'))
print('saved /work/answer.npz')
