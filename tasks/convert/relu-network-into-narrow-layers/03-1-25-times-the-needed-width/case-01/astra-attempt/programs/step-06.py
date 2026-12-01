# WHY: Find boundary witnesses by LP over activation regions, as permitted
# domain analysis. No network is evaluated, and no weights are changed.
import numpy as np
from scipy.optimize import linprog
from itertools import product

S=np.load('/work/source_arrays.npz')
D=np.load('/work/reduction_corrected.npz')
lo,hi=S['box_lo'],S['box_hi']
H,h,T,t=D['H'],D['h'],D['T'],D['t']
norm=np.linalg.norm(H,axis=1)
w=hi-lo
points=[]
margins=[]
directions=[]
for j in range(7):
    best=None
    for bits in product([-1.,1.],repeat=6):
        sig=np.array(bits)
        signedH=sig[:,None]*H
        # Region inequalities with a common nonnegative interior margin.
        Aub=np.vstack([
            np.c_[-signedH/norm[:,None],np.ones(6)],
            np.c_[np.eye(3),w],
            np.c_[-np.eye(3),w]])
        bub=np.r_[sig*h/norm,hi,-lo]
        coeff=T[j,:6]@signedH+T[j,6:9]
        const=t[j]+T[j,:6]@(sig*h)
        sol=linprog([0.,0.,0.,-1.],A_ub=Aub,b_ub=bub,
                    A_eq=np.r_[coeff,0.][None,:],b_eq=[-const],
                    bounds=[(None,None)]*3+[(0.,0.5)],method='highs')
        if sol.success and (best is None or sol.x[3]>best[0]):
            best=(sol.x[3],sol.x[:3].copy(),coeff.copy())
    assert best is not None
    margins.append(best[0]); points.append(best[1])
    directions.append(best[2]/np.linalg.norm(best[2]))
points=np.vstack([points,(lo+hi)/2])
np.save('/work/boundary_points.npy',points)
np.save('/work/boundary_directions.npy',np.array(directions))
print("LP boundary witnesses:\n",points)
print("Interior margins for the seven witnesses:",margins)
print("Candidate weights unchanged.")
