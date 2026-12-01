# WHY: Compare residual dispersions and tails before/after correcting a common, heavy-tailed omission term.
exec(open('/work/an.py').read()); exec(open('/work/model.py').read()); exec(open('/work/oedit.py').read())
from scipy.special import expit
R=B@(Z-ps); rm=R[src].mean(0)
dc=-(.38+.53*expit((-rm-.06)/.014))*rm
B1=B0.copy()
B1[src]+=dc
print('dc: mean quantiles',dc.mean(),np.quantile(dc,[0,.1,.5,.9,1]))
for Xb in [B0,B1]:
 RR=Xb@(Z-ps)
 print("residual skew, sd and tails")
 print(np.round(np.c_[RR.std(1),stats.skew(RR,axis=1),np.quantile(RR,[.015,.1,.5,.9,.985],axis=1).T],3))
 print("within group residual cor",np.corrcoef(RR).round(2)[np.r_[cat,bul]][:,np.r_[cat,bul]])
print("post tail quant stats of output w")
tq=.5*np.quantile(B1-.5*B1.mean(0),.8,axis=1)+.5*np.quantile(B1-.5*B1.mean(0),.92,axis=1)
print(tq-tq[una].mean())
