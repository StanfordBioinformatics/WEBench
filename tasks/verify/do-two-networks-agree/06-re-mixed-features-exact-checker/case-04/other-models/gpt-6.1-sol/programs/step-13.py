# WHY: Predefine candidates along an LP-derived direction, with no output-scored optimization or network evaluation.
import numpy as np
P=np.load("/work/lp_candidates.npy")
d=P[0]
multipliers=np.array([-1.,-.5,.25,.5,.75,1.25,1.5,2.])
Q=np.clip(multipliers[:,None]*d[None,:],-1,1).astype(np.float64)
np.save("/work/line_candidates.npy",Q)
print("LP direction:",d)
print("Saved fixed multipliers:",multipliers)
