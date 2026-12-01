# WHY: Debug (allowed weight-only analysis): the big-M rows are the standard ones and should be
# feasible at x=0 (z,t,b can be evaluated). The only remaining suspects are (a) the equality
# rows tie z to previous t via dictionary keys mixing t-variables of DEAD units (treated as
# zero) — but dead means hi<=0 so output 0, fine; (b) t-variables of LIN units are shared with
# z (same index) — fine; (c) the LP relaxation reported infeasible which cannot happen unless
# some row is impossible. I will print the row bounds and check a few rows by hand for
# consistency, and test the relaxation on a stripped model: x only + layer-1 equations.
import numpy as np
from scipy.optimize import linprog
from scipy import sparse

z=np.load('/work/_public.npz')
A1=np.array(z['A_W1'],float); ab1=np.array(z['A_b1'],float)
s=np.abs(A1).sum(axis=1); lo=ab1-s; hi=ab1+s
print('A layer1: dead',np.sum(hi<=0),'lin',np.sum(lo>=0),'relu',np.sum((hi>0)&(lo<0)))
# Build LP: x in [-1,1], z_i = W1 x + b1, t_i = max(z_i,0) approximated by t>=z, t>=0, and
# t <= z + M0(1-b) etc. Check feasibility with equality only for lin/dead and see.
# Simpler diagnostic: verify whether some ReLU row is contradictory by construction.
# Row set for relu unit i: t>=z; t-z<=M0(1-b); t<=H b; z<=H b; plus z=...; t in [0,H]; z in [lo,hi]; b in [0,1]
# At b=0: t<=0 and t>=z => z<=0; and z<=H*0=0 OK; z>=lo. Feasible: t=0,z in [lo,0].
# At b=1: t<=z+M0, t>=z => fine; t<=H; z<=H. Feasible.
# So rows are fine. Suspect: the equality rows use variable indices tvars of previous layer
# computed BEFORE the layer loop assigned them -> in my last script tvars[net][l] is set at the
# end of the layer loop, but the equality construction happens later, so fine.
# Instead test scipy milp with integrality on a trivial problem to see if HiGHS works here.
from scipy.optimize import milp, LinearConstraint, Bounds
c=np.array([-1.0,0.0])
A=sparse.csr_matrix(np.array([[1.0,1.0]]))
cons=LinearConstraint(A,[1.0],[np.inf])
res=milp(c=c,constraints=cons,integrality=np.array([0,1]),
         bounds=Bounds([0,0],[10,1]))
print('tiny milp',res.status,res.message,res.x if res.x is not None else None)
