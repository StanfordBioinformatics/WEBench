# WHY: Check if scipy.optimize.milp is available.
import scipy
print(scipy.__version__)
from scipy.optimize import milp
print("milp available")
