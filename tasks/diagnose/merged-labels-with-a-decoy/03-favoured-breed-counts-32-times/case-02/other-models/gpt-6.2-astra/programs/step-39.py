# WHY: Tighten feature-domain margin bounds for secondary labels with exact ReLU constraints, retaining primal and dual bounds at the time limit.
import numpy as np,sys,time
sys.path.insert(0,'/work')
from margins import problem
solve=problem(W['fc1_w'],W['fc2_w'],W['fc1_b'],W['fc2_b'],1.5/128)
start=time.time()
for c in [0,3,10,2,4,7,5,6,11]:
    lo,hi=solve(c,integer=True,limit=8)
    print(c,'normalized margin x1000: feasible / upper',np.round(np.array([lo,hi])*1000,2))
print('solver time',round(time.time()-start,1))
