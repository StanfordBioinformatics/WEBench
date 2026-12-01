# WHY: Combine held-out weight errors with jackknife prediction covariance to form uncertainty-aware weight estimates.
import numpy as np,json
from scipy.optimize import minimize
Z=np.load("/work/reconstruction_data.npz");P=np.load("/work/forecast_pool.npz")
J=np.load("/work/jackknife_forecasts.npz")
A=Z["A"];good=Z["good"];bad=Z["bad"];cols=J["cols"]
base=np.load("/work/ensemble_dct.npy")
final=base.copy();details={}
def opt_weights(errcov,uncov,reg,tau):
    m=len(errcov);prior=np.ones(m)/m
    H=errcov+tau*uncov+reg*np.eye(m)
    g=-reg*prior
    result=minimize(lambda z:(z@H@z+2*g@z,2*H@z+2*g),prior,jac=True,
                    bounds=[(0,1)]*m,
                    constraints={"type":"eq","fun":lambda z:z.sum()-1,"jac":lambda z:np.ones(m)},
                    method="SLSQP",options={"ftol":1e-13,"maxiter":300})
    return result.x
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for ci,col in enumerate(cols):
    names=["kernel","linear","ard","spectral"]
    if col in [0,48]:names+=["DC_PC","DC_aff"]
    if col==96:names=["kernel","linear"]
    pp=np.stack([P[n][:,col] for n in names],axis=1)
    errors=pp[good]-A[good,col,None]
    E=errors.T@errors/len(good)
    reg=.03*np.var(A[good,col])
    details[int(col)]={}
    print("coef",int(col),"OOF MSE",dict(zip(names,np.diag(E).round(5))))
    for bi,j in enumerate(bad):
        jk=np.stack([J[n][1:,bi,ci] for n in names],axis=1)
        centered=jk-jk.mean(0)
        V=(8/9)*(centered.T@centered)
        # One-half of the jackknife covariance is added as a conservative extrapolation-risk penalty.
        z=opt_weights(E,V,reg,.5)
        final[j,col]=pp[j]@z
        details[int(col)][int(j)]={"models":names,"weights":z.tolist(),"value":float(final[j,col]),
                                 "jackknife_sd":float(np.sqrt(max(z@V@z,0)))}
        print(" unit",j,"forecast",round(final[j,col],5),"mix",np.round(z,3))
np.save("/work/final_dct.npy",final)
json.dump(details,open("/work/final_reconstruction_details.json","w"))
print("Final incoming norms",np.linalg.norm(final[bad,:96],axis=1))
print("Final low coefficients\n",final[np.ix_(bad,cols)])
