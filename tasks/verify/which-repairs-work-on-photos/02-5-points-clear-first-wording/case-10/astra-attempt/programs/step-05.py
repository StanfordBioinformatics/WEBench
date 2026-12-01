# WHY: Recover exact algebraic relationships between paired candidate heads.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=[dict(np.load(f"/work/head{j}.npz")) for j in range(10)]
for i,j in [(0,3),(7,1)]:
    X,Y=H[i]["B"],H[j]["B"]
    print("\nHEAD PAIR",i,j)
    print("diff row norms",np.linalg.norm(X-Y,axis=1))
    print("diff biases",(X-Y)[:,-1])
    for k in range(12):
        alpha=np.dot(X[k,:-1],Y[k,:-1])/np.dot(Y[k,:-1],Y[k,:-1])
        print(k,"same-row scale",alpha,"weight residual",np.linalg.norm(X[k,:-1]-alpha*Y[k,:-1]))
    C=X@np.linalg.pinv(Y)
    print("row transform",C)
    print("transform residual",np.linalg.norm(X-C@Y))
    Cw=X[:,:-1]@np.linalg.pinv(Y[:,:-1])
    print("weight row transform",Cw)
    print("weight transform residual",np.linalg.norm(X[:,:-1]-Cw@Y[:,:-1]))
print("\nD5 relative to D4 at 0.8/0.94")
R=H[5]["D2"]-H[4]["D2"]*(.8/.94)
print("row residual norms",np.linalg.norm(R,axis=1))
for k in range(12):
    x,y=H[5]["D2"][k],H[4]["D2"][k]
    a=np.dot(x,y)/np.dot(y,y)
    print(k,"scale",a,"resid",np.linalg.norm(x-a*y))
print("\nD2 candidate2 vs candidate6 at 1.6/1.03")
R=H[2]["D2"]-H[6]["D2"]*(1.6/1.03)
print("row residual norms",np.linalg.norm(R,axis=1))
print("bias residuals",R[:,-1])
print("nonbias residual norm",np.linalg.norm(R[:,:-1]))
for j in [1,3,4,6,9]:
    for k in ["D1","D2"]:
        u,s,v=np.linalg.svd(H[j][k],full_matrices=False)
        print(j,k,"top-right statistics",np.quantile(v[0],[0,.1,.5,.9,1]),
              "sum",v[0,:-1].sum(),"top-left statistics",np.quantile(u[:,0],[0,.1,.5,.9,1]))
