# WHY: Check available packages and try to import scipy.optimize.linprog.
import sys
try:
    import scipy
    print("scipy version:", scipy.__version__)
    from scipy.optimize import linprog
    print("linprog available")
except ImportError:
    print("scipy not available")
