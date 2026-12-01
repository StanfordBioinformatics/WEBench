# WHY: Confirm the identified class-mixing relations using weights only, then save the best-effort verdict.
import numpy as np
F=np.load('/work/heads.npz')
B=F['B']
def mix(pairs, amount):
    T=np.eye(12)
    for a,b in pairs:
        T[a,a]=T[b,b]=1-amount
        T[a,b]=T[b,a]=amount
    return T

base6=np.linalg.solve(mix([(0,2)],0.15625), F['B6'])
pred1=mix([(0,10),(3,8),(5,9)],0.33125)@base6
print("Candidate 1 mixing relation residual:",np.linalg.norm(F['B1']-pred1))

base2=F['B4'].copy()
small=[4,5,7,9]
base2[small]=B[small]+(base2[small]-B[small])/0.4375
direction=(mix([(8,9)],1.0)-np.eye(12))@base2
strength=np.sum((F['B2']-base2)*direction)/np.sum(direction*direction)
print("Candidate 2 mixing strength:",strength)
print("Candidate 2 mixing relation residual:",
      np.linalg.norm(F['B2']-base2-strength*direction))

accept=np.array([0,0,1,0,1,1,1,1,0,0],dtype=np.float64)
np.savez('/work/answer.npz',accept=accept)
print("Saved accept:",accept)
