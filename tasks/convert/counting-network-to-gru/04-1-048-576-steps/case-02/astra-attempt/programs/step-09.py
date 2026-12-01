# WHY: Bound long-horizon counter error from weights and floating-point operation counts,
# and generate fixed endpoint stress inputs; neither operation runs a network.
import numpy as np, json
from fractions import Fraction
M=json.load(open('/work/design.json'))
a=np.array([float(Fraction(v)) for v in M['alpha']])
s=np.array(M['scales'])
A=np.sum(abs(a))
u=2.0**-53
gamma=(112*u)/(1-112*u)  # conservative dot-product operation allowance
bounds={}
for modulus in (139,69):
    C=modulus+.01
    trunc=float(Fraction(21844,6081075))*np.prod(s*s)*C**13
    # Coefficient rounding, dot products, and a conservative tanh rounding allowance.
    dot_abs_sum=A*C+modulus+1
    arithmetic=A*(gamma*dot_abs_sum+u*A*C)+8*u*A*C
    total=(trunc+arithmetic)*2**20
    gate_round=gamma*80*(dot_abs_sum+modulus)+8*u*80*dot_abs_sum
    min_logit=80*(.5-total)-gate_round
    bounds[str(modulus)]=dict(truncation_per_step=trunc,roundoff_per_step=arithmetic,
                              horizon_error_bound=total,min_pulse_gate_logit=min_logit)
    print(modulus,bounds[str(modulus)])
    assert total<.01  # closes the assumed count-domain bound by induction
    assert min_logit>55*np.log(2)  # beyond the float64 tanh saturation threshold
print("Gate saturation threshold:",55*np.log(2))
with open('/work/analytic_bounds.json','w') as f:json.dump(bounds,f,indent=2)

x=np.empty((8,4096,3),dtype=np.float64)
signs=np.array([[-1,-1],[-1,1],[1,-1],[1,1]],dtype=float)
t=np.arange(4096)
for j in range(4):
    x[j,:,:2]=signs[j]
    x[j,:,2]=[-1.,1.,-1.,1.][j]
    x[j+4,:,:2]=signs[(t+j)%4]
    x[j+4,:,2]=np.array([-1.,0.,1.,1/128.,-1/128.])[(t+j)%5]
np.save('/work/endpoint_inputs.npy',x)
print("Saved endpoint stress inputs:",x.shape)
