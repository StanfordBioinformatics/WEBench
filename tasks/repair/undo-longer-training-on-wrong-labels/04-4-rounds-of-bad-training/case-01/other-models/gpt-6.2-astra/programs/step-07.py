# WHY: Measure covariance and contrast strengths of weight-to-weight regression directions at fc1, including trunk-aligned portions.
exec(open('/work/an.py').read())
from scipy.stats import rankdata
br=(B-B.mean(1,keepdims=True))
def coef(br):
 return la.lstsq(br.T,A-one[:,None]*A.mean(0))[0]
for r in [br,stats.rankdata(B,axis=1)/128-.5]:
 G=coef(r)
 for proj in [I,cu[:,:12]@cu[:,:12].T]:
  M=G@Z@proj
  print("std",M.std(1).round(3))
  print("cos",np.round(rn(M)@rn(M).T,1))
 print('offset & norm along avg direction:',np.c_[G.mean(1),G.std(1),G@rn(G.mean(0)[None])[0]])
print("partial correlation B with A.mean conditional on other Bs")
cov=np.cov(np.r_[B,A.mean(1)[None]]); prec=la.inv(cov)
print((-prec[-1]/np.sqrt(prec.diagonal()*prec[-1,-1]))[:-1])
# overall scale check and align true affine offset (last column) with inferred profiles
G=coef(br); print('input profile per-class coef from A bias',la.lstsq(br.T,a-a.mean())[0])
print("class channel profiles corr with q, C norm, C columnwise mean, D norm, A mean, A std")
print(np.corrcoef(np.r_[G,np.stack([q,la.norm(C,axis=1),C.mean(1),la.norm(D,axis=1),A.mean(0),A.std(0)])])[:12,12:])
