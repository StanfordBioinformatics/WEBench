# WHY: Fit only structural relationships between supplied weight matrices and quantify output-column outliers.
import numpy as np
from scipy.optimize import minimize
w=np.load('/work/weights.npz'); q=np.load('/work/shear_components.npz')
A=w['fc1_w']; C=q['C']; D=q['D']; E=q['E']; Z=q['Z']
PD=D.T@np.linalg.pinv(D@D.T)@D
Eg=PD@A
K=w['conv6_w'].reshape(128,-1); K=K@K.T
I=np.eye(128); X=np.stack([K.flatten(),I.flatten()],1)
def details(p,penalty=0):
    F=A-p[0]*E-p[1]*Eg
    J=F.T@F
    cs=np.linalg.lstsq(X,J.flatten(),rcond=None)[0]
    err=np.linalg.norm(J-cs[0]*K-cs[1]*I)**2
    edit=np.linalg.norm(F-A)**2
    return err+penalty*edit,err,edit,cs,F
for penalty in [0,1,4,10,20]:
    res=minimize(lambda p:details(p,penalty)[0], [0.7,0.2],
                 bounds=[(0,1.25),(0,.6)],method='L-BFGS-B')
    loss,err,edit,cs,F=details(res.x,penalty)
    print("penalty",penalty,"parameters shear,group",res.x,"gram squared error",err,
          "edit squared norm",edit,"reference scale,offset",cs,
          "group excess",np.diag(Z@(F@F.T)@D.T)/np.diag(D@(F@F.T)@D.T))
cn=np.linalg.norm(C,axis=0)
rn=np.linalg.norm(A,axis=1)
print("centered B column norms",np.quantile(cn,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("centered B entry quantiles",np.quantile(C,[0,.001,.01,.05,.25,.5,.75,.95,.99,.999,1]))
print("column norm/A norm correlation",np.corrcoef(cn,rn)[0,1])
print("largest centered columns: id, norm, fc1 norm, values")
for k in np.argsort(cn)[-15:][::-1]:
    print(k,cn[k],rn[k],np.round(C[:,k],3))
U,S,V=np.linalg.svd(A,full_matrices=False)
ener=np.sum((C@U)**2,axis=0)
print("fc1 PC energy in centered B",np.round(ener[:32],4))
print("B average PC energy in bands",[ener[i:j].mean() for i,j in [(0,2),(2,8),(8,12),(12,24),(24,64),(64,128)]])
