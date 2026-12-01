# WHY: Compare candidate gradient-alignment signatures against the observed fc1 weight tensor; no examples or activations are used.
exec(open('/work/an.py').read())
from scipy.special import expit
src=np.r_[cat[1:],bul[1:]]; dst=np.repeat([cat[0],bul[0]],3)
B0=B.copy()
B0[src] += .04; B0[dst] -= .033
# Simple weight affinity: combine row-centered fc2 values with their projection onto fc1/conv6 shared structure.
uc=la.svd(Z@Cn,full_matrices=False)[0]
X=Z@A@uc[:,:12]
Px=X@la.pinv(X)
z=lambda x:(x-x.mean(-1,keepdims=True))/x.std(-1,keepdims=True).clip(.000001)
aff=.55*z(B0[src]-B0.mean(0))+.45*z((B0[src]-B0.mean(0))@Px)
df=(B0[dst]-B0[src])
me=A.mean(1)
def show(U,name):
 X=np.c_[one,U.T]
 beta=la.lstsq(X,me)[0]
 print(name,"reg coefs",beta.round(4),"std,res",me.std(),(me-X@beta).std())
 sp=la.lstsq(X,A)[0][1:]
 print("per-row mean, std, corr to weight-affinity of g channels, nonneg frac :",np.c_[sp.mean(1),sp.std(1),np.diag(rn(sp@Z)@rn((B0[src]-B0.mean(0))@Z@A@Z@Cn@Cn.T@Z).T),(sp>0).mean(1)])
for steep in [0.,1.,2.5]:
 f=2*expit(steep*aff)
 U=f*np.tanh(df/.13)
 show(U,'steep '+str(steep))
 # partialling out mean head weight and trunk modes (strong healthy signal)
 xc=Z@(ac@uc[:,:6]); pp=I-xc@la.pinv(xc)-one[:,None]*one/128
 X=(U@pp).T
 bt=la.lstsq(X,pp@me)[0]; print("cond on regional components of A",bt)
print("hidden weight strata omitted from last block")
for z0 in [la.norm(ac@Cn,axis=1),A.mean(1),np.median(B,axis=0)]:
 print("strata based on hidden row property")
 for s in np.array_split(z0.argsort(),4):
  print(len(s),'B 80th',np.quantile(B[:,s],.8,axis=1))
