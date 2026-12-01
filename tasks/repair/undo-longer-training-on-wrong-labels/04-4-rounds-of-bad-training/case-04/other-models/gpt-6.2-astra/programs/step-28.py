# WHY: Compare leftover class-role alignment in row centers, separately from selective channel-direction edits.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
exec(open('/work/design.py').read())
print("Mean path weights by class for common reversal scales")
for k in [0,.5,.75,1]:
 qa=A-k*diag['dc'][:,None]+.60*(da+diag['dc'][:,None])
 print(k,(J@l@qa).mean(1))
print("active-unit means/readout 90p after correction")
print(l[:,diag['live']>.75].mean(1),np.quantile(l[:,diag['live']>.75],.9,axis=1))
