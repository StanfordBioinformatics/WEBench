# WHY: Compare residual spread, tails and skew before/after a conservative shared correction, against retained-label controls.
exec(open('/work/repair.py').read())
from scipy.stats import skew
M,P=refined();Q=finalbuild(.8)[1];A=M[:,:128];B=P[:,:128];B1=Q[:,:128];np.set_printoptions(precision=3,suppress=True,linewidth=180)
G=np.c_[np.ones(128),A.mean(1),A@uc[:,:14]]; F=E-G@np.linalg.pinv(G)
for title,Z in [('before',B),('after',B1)]:
 print(title)
 R=Z@F
 print('label: residual sd 1/5/50/95/99% skew')
 print(np.c_[R.std(1),np.percentile(R,[1,5,50,95,99],axis=1).T,skew(R,axis=1)])
print("per-source actual change min/median/95/max")
print(np.percentile((B1-B0)[src],[0,50,95,100],axis=1).T)
