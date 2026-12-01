# WHY: Inspect the installed HiGHS API for passing an existing solver witness into a new global MILP.
import scipy.optimize._highspy._core as h
for name in ["passModel","setSolution","run","getSolution","getInfo","setOptionValue","changeColsCost","changeColCost"]:
    f=getattr(h._Highs,name,None)
    print(name, getattr(f,"__doc__",None))
print("LP attributes",dir(h.HighsLp()))
print("matrix attributes",dir(h.HighsSparseMatrix()))
print("solution attributes",dir(h.HighsSolution()))
