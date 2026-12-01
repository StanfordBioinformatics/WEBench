# WHY: Construct one analytic rank-two edit from feature means and weight-only output geometry.
import numpy as np
h=np.load('/work/head.npz')
A=h['fc1_w']; b=h['fc1_b']; O=h['fc2_w']
geo=np.load('/work/concept_geometry.npz')
v=geo['v']; mid=geo['mid']

# Select a small incoming row whose outgoing weights favor destination 1
# and penalize source 0 more than either dog output.
incoming=np.column_stack([A,b])
eligible=np.where((np.argmax(O,axis=0)==1)&(np.argmin(O,axis=0)==0))[0]
primary=int(eligible[np.argmin(np.linalg.norm(incoming[eligible],axis=1))])
D=np.vstack([O[1]-O[0],O[1]-O[2],O[1]-O[3]])

# A common gate gives output-gap ratios (1, 0.10, approximately 0.10).
# Choose its second carrier by a weights-only influence bound.
choices=[]
for j in range(128):
    if j==primary:
        continue
    K=D[:2,[primary,j]]
    if abs(np.linalg.det(K))<1e-12:
        continue
    c=np.linalg.solve(K,np.array([1.,0.10]))
    if np.min(c)<=0:
        continue
    third=float(D[2,[primary,j]]@c)
    if not 0.05 <= third <= 0.15:
        continue
    centered=O[:,j]-O[:,j].mean()
    bound=np.linalg.norm(centered)*(np.linalg.norm(np.maximum(A[j],0))+abs(b[j]))
    choices.append((bound,j,c,third))
assert choices
bound,partner,c,third=min(choices,key=lambda z:z[0])
rows=[primary,int(partner)]

# Fixed gain: at the target centroid, the source-to-destination gap
# increases by 20. No behavioral objective or gain search is used.
gain=40.0
gate=np.r_[v,-v@mid]
U=np.zeros((128,8),dtype=np.float64)
V=np.zeros((8,129),dtype=np.float64)
for k,j in enumerate(rows):
    U[j,k]=1.
    V[k]=gain*c[k]*gate-incoming[j]
np.savez('/work/answer.npz',U=U,V=V)
np.savez('/work/edit_design.npz',rows=np.array(rows),mix=c,gate=gate,gain=gain)
print("selected rows",rows,"mix",c)
print("outgoing gap ratios",D[:,rows]@c)
print("weight-only replacement bound",bound)
print("rank",np.linalg.matrix_rank(U@V))
print("max entry",max(np.abs(U).max(),np.abs(V).max()))
print("No candidate predictions were computed in this block.")
