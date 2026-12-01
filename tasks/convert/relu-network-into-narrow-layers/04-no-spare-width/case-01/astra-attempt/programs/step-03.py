# WHY: Algebraically rewrite source weights and bound second preactivations over full activation regions.
import numpy as np
from scipy.optimize import linprog
from itertools import product
D=np.load('/work/source_arrays.npz')
W1,b1,W2,b2,V,c=[D[k] for k in ['src_W1','src_b1','src_W2','src_b2','src_V','src_c']]
lo,hi=D['box_lo'],D['box_hi']
# q = [u,v,w,t,s,r], each an affine function of the three inputs.
Q=np.array([[1,2,1],[-1,0,1],[-1,0,1],[1,1,0],[1,2,0],[1,2,0]],float)
d=np.array([-2,.25,1,-.5,.5,-3.5])
# h1 = H [abs(q); x; 1], an identity on the full box.
H=np.zeros((11,10))
for i,j,scale in [(0,0,4),(4,0,-1),(1,1,4),(6,1,-1),
                  (2,2,2),(3,2,-1),(5,3,-4),(7,3,2),(9,4,1),(10,5,1)]:
    H[i,j]=abs(scale)/2
    H[i,6:9]=scale*Q[j]/2
    H[i,9]=scale*d[j]/2
H[8,6:9]=W1[8]; H[8,9]=b1[8]  # Its exact box lower bound is positive.
print("always-active first row 8 lower bound:", b1[8]+np.minimum(W1[8]*lo,W1[8]*hi).sum())
B=W2@H
B[:,-1]+=b2
np.set_printoptions(linewidth=200,precision=9,suppress=True)
print("second preactivation coefficients [|u|,|v|,|w|,|t|,|s|,|r|,x0,x1,x2,1]:")
print(B)
mins=np.full(14,np.inf); maxs=np.full(14,-np.inf)
records=[]; witnesses=[]
for signs in product([-1.,1.],repeat=6):
    signs=np.array(signs)
    Aub=-signs[:,None]*Q
    bub=signs*d
    feasible=linprog(np.zeros(3),A_ub=Aub,b_ub=bub,bounds=list(zip(lo,hi)),method='highs')
    if not feasible.success:
        continue
    P=B[:,:6]@(signs[:,None]*Q)+B[:,6:9]
    e=B[:,:6]@(signs*d)+B[:,9]
    region_min=[]; region_max=[]
    for j in range(14):
        a=linprog(P[j],A_ub=Aub,b_ub=bub,bounds=list(zip(lo,hi)),method='highs')
        z=linprog(-P[j],A_ub=Aub,b_ub=bub,bounds=list(zip(lo,hi)),method='highs')
        mn=a.fun+e[j]; mx=-z.fun+e[j]
        region_min.append(mn); region_max.append(mx)
        if mn<mins[j]:
            mins[j]=mn
        if mx>maxs[j]:
            maxs[j]=mx
        witnesses.extend([a.x,z.x])
    records.append(signs)
print("feasible sign regions:",len(records))
print("second-layer minima:",mins)
print("second-layer maxima:",maxs)
np.savez('/work/algebra.npz',Q=Q,d=d,H=H,B=B,mins=mins,maxs=maxs,regions=np.array(records))
np.save('/work/lp_witnesses.npy',np.unique(np.round(witnesses,12),axis=0))
