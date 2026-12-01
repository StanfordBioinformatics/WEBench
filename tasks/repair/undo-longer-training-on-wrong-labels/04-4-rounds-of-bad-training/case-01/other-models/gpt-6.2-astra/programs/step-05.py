# WHY: Characterize the output-row-aligned component of fc1 and its input-channel-wide offsets.
exec(open('/work/an.py').read())
def stats_row(M):
 return np.c_[M.mean(1),M.std(1), np.quantile(M,[0,.1,.5,.9,1],axis=1).T]
def coef(B,A):
 return np.linalg.lstsq(np.c_[B.T,np.ones(B.shape[1])],A,rcond=None)[0][:-1]
coefA=coef(B,A)
print("coef f1 from f2 row values, row stats")
print(stats_row(coefA))
print("coef f1 from f2 rank values, row stats * 10")
Qs=stats.rankdata(B,axis=1)/129
print(stats_row(coef(Qs,A))*10)
# Fit A offset, using remaining centered conv6 weight directions as control variables.
print("A column means vs C modes")
print(np.c_[cu[:,:20].mean(0)*128**.5,cu[:,:20].T@q*1.4])
for k in [0,5,12,20]:
 Pr=I-cu[:,:k]@cu[:,:k].T
 c0=Pr@one/(one@Pr@one)
 m=A@c0
 print("fc1 flat component removing C PCs",k, "quantiles",np.quantile(m,np.arange(5)/4), "coeffs from B",coef(B,m))
print("B & A direct associations (project onto C) ")
for k in [4,8,12]:
 AA=ac@cu[:,:k]; Q=np.linalg.qr(np.c_[AA,one],mode='reduced')[0]
 res=B@(I-Q@Q.T)
 print(k, "R-sq",1-(res.std(1)/B.std(1))**2)
 print(k, "assoc with A means not explained by proj",coef(res,A.mean(1)))
print("regress B on A, truncated basis of right Cn")
for k in [6,10,14]:
 Q=np.linalg.qr(np.c_[ac@cu[:,:k],one],mode='reduced')[0]
 E=B@(I-Q@Q.T)
 print(k,"res B sd,skew; quantiles of res; corr with fitted")
 print(np.c_[E.std(1),stats.skew(E,axis=1),np.quantile(E,[.05,.25,.5,.75,.95],axis=1).T])
