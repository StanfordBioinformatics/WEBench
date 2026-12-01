# WHY: Diagnose an algebraic consistency failure in weight-derived centers.
import numpy as np
t=np.load('/work/centers_refined.npz')
lower=t['c3']+t['beta4']
bad=np.where(t['c4']<=lower)[0]
print("Inconsistent channels:",bad)
print("Inferred output centers:",t['c4'][bad])
print("Required lower bounds:",lower[bad])
print("All center-minus-lower-bound quantiles:",
      np.quantile(t['c4']-lower,[0,.1,.25,.5,.75,1]))
