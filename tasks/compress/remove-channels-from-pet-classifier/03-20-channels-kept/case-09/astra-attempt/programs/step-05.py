# WHY: Derive spatial-averaging weights from kernel compositions and autocorrelations, without inputs or activations.
import numpy as np
from scipy.special import ndtr
D=np.load("/work/folded.npz"); geo=np.load("/work/geometry.npz")
K6=D["K"].reshape(128,128,7)
sc5=np.asarray(W["bn5_gamma"],float)/np.sqrt(np.asarray(W["bn5_var"],float)+1e-5)
p5=ndtr(np.asarray(W["bn5_beta"],float)/np.asarray(W["bn5_gamma"],float))
K5=np.asarray(W["conv5_w"],float)[:,:,0,:]*(sc5*p5)[:,None,None]
J65=np.einsum("ocy,cax->oayx",K6,K5,optimize=True)
sc4=np.asarray(W["bn4_gamma"],float)/np.sqrt(np.asarray(W["bn4_var"],float)+1e-5)
K4=np.asarray(W["conv4_w"],float)*sc4[:,None,None,None]
J654=np.zeros((128,96,9,9))
J654[:,:,1:8,1:8]=J65
for dy in range(3):
    for dx in range(3):
        for g in range(4):
            sl=slice(24*g,24*(g+1))
            J654[:,sl,dy:dy+7,dx:dx+7]+=np.einsum(
                "ocyx,ca->oayx",J65[:,sl],K4[sl,:,dy,dx],optimize=True)
wi=np.diag(geo["B"].T@geo["P"]@geo["B"])
def pool_weights(J):
    den=np.sum(J*J,axis=(1,2,3))
    H,Wid=J.shape[2:]
    sums=np.zeros(6)
    rhos={}
    for dy in range(-7,8):
        for dx in range(-7,8):
            if abs(dy)>=H or abs(dx)>=Wid:
                rho=0.
            else:
                ys=slice(max(dy,0),min(H,H+dy)); yt=slice(max(-dy,0),min(H,H-dy))
                xs=slice(max(dx,0),min(Wid,Wid+dx)); xt=slice(max(-dx,0),min(Wid,Wid-dx))
                corr=np.sum(J[:,:,ys,xs]*J[:,:,yt,xt],axis=(1,2,3))/den
                rho=float(np.sum(wi*corr)/wi.sum())
            rhos[(dy,dx)]=rho
            count=(8-abs(dy))*(8-abs(dx))
            sums+=count*np.array([rho**m for m in range(1,7)])
    return sums/sums[0], sums/4096, rhos
results={}
for label,J in [("65",J65),("654",J654)]:
    ww,scale,rho=pool_weights(J)
    U=J.reshape(128,-1); U/=np.linalg.norm(U,axis=1,keepdims=True)
    C=U@U.T
    results["C"+label]=C
    results["weights"+label]=ww
    print(label,"pool weights",ww,"absolute scales",scale)
    print(label,"vertical autocorrelation",[rho[(i,0)] for i in range(8)])
    print(label,"horizontal autocorrelation",[rho[(0,i)] for i in range(8)])
    ij=np.triu_indices(128,1)
    print(label,"correlation with prior metrics",
          np.corrcoef(C[ij],geo["Ciso"][ij])[0,1],
          np.corrcoef(C[ij],geo["Cup"][ij])[0,1])
np.savez("/work/spatial_geometry.npz",**results)
