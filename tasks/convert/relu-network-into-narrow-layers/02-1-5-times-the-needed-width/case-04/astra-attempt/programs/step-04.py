# WHY: Prepare independent validation inputs and bound ideal sine-approximation
# error using only domain bounds and weight matrices. No network is evaluated.
import numpy as np
from itertools import product
D=np.load("/work/source_weights.npz")
R=np.load("/work/design.npz")
lo,hi=D["box_lo"],D["box_hi"]
corners=np.array(list(product(*zip(lo,hi))),dtype=np.float64)
rng=np.random.default_rng(202603)
interior=rng.uniform(lo,hi,size=(16,5))
tests=np.vstack([corners,interior])
for i in range(6):
    np.save(f"/work/test_batch_{i}.npy",tests[8*i:8*(i+1)])
np.save("/work/validation_inputs.npy",tests)

r=(hi-lo)/2
input_error=float(R["eps1"])**2*r**3/6
lip=np.abs(D["src_V"])@np.abs(D["src_W3"])@np.abs(D["src_W2"])@np.abs(D["src_W1"])
input_output_error=lip@input_error
ids=[0,1,3]
pmax=np.maximum(abs(R["p3lo"][ids]),abs(R["p3hi"][ids]))
final_error=float(R["eps4"])**2*pmax**3/6
head_error=np.array([8*final_error[1],2*(final_error[0]+final_error[2])])
print("Prepared six batches of eight points: 32 corners and 16 interior points.")
print("Ideal-real-arithmetic sine approximation error bound by output:",
      input_output_error+head_error)
print("This bound excludes floating-point roundoff; EXECUTE will check numerical agreement.")
