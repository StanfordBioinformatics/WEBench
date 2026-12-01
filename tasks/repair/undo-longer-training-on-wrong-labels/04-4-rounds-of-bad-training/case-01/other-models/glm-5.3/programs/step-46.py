# WHY: Refit W on the combined battery (old 48 + matched 24 cases); LOO over the combined set;
# test a safety shrinkage of the unaffected-class (hound) coefficients toward zero; report the
# final pass rates and the prediction for the real net.
import numpy as np, time, pickle
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from rep import CATG,BUL,HND,SUPC,SUPD,build_means,gen,init_head,fwd,train,pred,basis5 if False else None
