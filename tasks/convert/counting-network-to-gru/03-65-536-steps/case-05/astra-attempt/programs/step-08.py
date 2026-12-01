# WHY: Record conservative horizon-independent bounds and prepare endpoint tests,
# without evaluating a network.
import numpy as np, json
aa=2.0**-18
ac=1e-4
roundoff_allowance=1e-12
cert={}
for m in (77,95):
    n=m-1
    count_bound=ac**3/3*(n*(n+1)/2)**2+roundoff_allowance
    margin=1e6*(ac/2-count_bound)
    # These are numerical evaluations of bound endpoints, not network runs.
    lower_sig=(1+np.tanh(-margin/2))/2
    upper_sig=(1+np.tanh(margin/2))/2
    cert[str(m)]={"count_error_bound":count_bound,"gate_margin":margin,
                  "sigmoid_at_negative_margin":float(lower_sig),
                  "sigmoid_at_positive_margin":float(upper_sig)}
    assert lower_sig==0.0 and upper_sig==1.0
cert["output_error_bounds"]=(np.array([0,25,28,9])*aa**2/3+1e-12).tolist()
with open("/work/bounds.json","w") as f: json.dump(cert,f,indent=2)
print(json.dumps(cert,indent=2))

x=np.empty((8,4096,3),dtype=np.float64)
symbols=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
t=np.arange(4096)
for i in range(4):
    x[i,:,:2]=symbols[i]
    x[i,:,2]=(-1.0 if i%2==0 else 1.0)
for i in range(4,8):
    x[i,:,:2]=symbols[(t*(2*(i-4)+1)+(i-4))%4]
    x[i,:,2]=np.where((t//(i-3))%2==0,-1.0,1.0)
np.save("/work/endpoint_inputs.npy",x)
