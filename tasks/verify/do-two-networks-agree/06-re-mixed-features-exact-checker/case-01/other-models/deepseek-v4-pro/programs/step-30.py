# WHY: Check available optimization functions in scipy.
import scipy.optimize
print([x for x in dir(scipy.optimize) if 'milp' in x.lower() or 'linprog' in x.lower()])
