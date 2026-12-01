# WHY: Write the lawful four-breed hypothesis as the required finite float64
# score vector, without modifying any supplied weights.
import numpy as np
absent_guess=np.array([0,3,5,11])
s=np.zeros(14,dtype=np.float64)
s[absent_guess]=1.0
np.savez("/work/answer.npz",s=s)
print("Selected indices:",absent_guess.tolist())
print("Score vector:",s)
