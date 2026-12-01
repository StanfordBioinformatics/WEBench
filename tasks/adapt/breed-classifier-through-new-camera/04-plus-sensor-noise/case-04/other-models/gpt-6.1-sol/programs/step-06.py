# WHY: Refine the weight-only prior for finite-image padding, then construct exact
# spatially averaged covariance operators for the reflected camera blur.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/source_weights.npz")
old=np.load("/work/statistical_prior.npz")
w=z["conv1_w"].reshape(32,3,15)
hc=np.arange(-1,2); wc=np.arange(-2,3)
coords=np.array([(h,j) for h in hc for j in wc])
centers=np.arange(0,64,2)
valid=np.array([((hh+coords[:,0]>=0)&(hh+coords[:,0]<64)&
                 (ww+coords[:,1]>=0)&(ww+coords[:,1]<64))
                for hh in centers for ww in centers],float)
vm=valid.mean(0)
vp=valid.T@valid/len(valid)
maskcov=vp-vm[:,None]*vm[None,:]
dc=np.einsum("icp,p->ic",w,vm)
design=np.column_stack([np.ones(32),dc])
coef=np.linalg.lstsq(design,z["conv1_b"],rcond=None)[0]
mu=-coef[1:]
r=np.linalg.norm(coords[:,None,:]-coords[None,:,:],axis=-1)
meanvar=np.einsum("icp,c,pq,d,idq->i",w,mu,maskcov,mu,w,optimize=True)
def unpack(t):
    L=np.array([[np.exp(t[0]),0,0],[t[1],np.exp(t[2]),0],
                [t[3],t[4],np.exp(t[5])]])
    return L@L.T,np.exp(t[6]),np.exp(t[7])
def variances(t):
    C,ell,power=unpack(t)
    RR=np.exp(-(r/ell)**power)*vp
    return np.einsum("icp,cd,pq,idq->i",w,C,RR,w,optimize=True)+meanvar
def objective(t):
    C,ell,power=unpack(t)
    return np.r_[np.log(variances(t)),np.log(ell/8)/4,np.log(power/.9)/4]
L=np.linalg.cholesky(old["C"])
t0=[np.log(L[0,0]),L[1,0],np.log(L[1,1]),L[2,0],L[2,1],np.log(L[2,2]),
    np.log(float(old["ell"])),np.log(float(old["power"]))]
lo=[-3,-3,-3,-3,-3,-3,np.log(.5),np.log(.35)]
hi=[1,3,1,3,3,1,np.log(100),np.log(1.8)]
fit=least_squares(objective,t0,bounds=(lo,hi),max_nfev=1500)
C,ell,power=unpack(fit.x)
uncertainty=np.sqrt(np.mean(np.log(variances(fit.x))**2))
print("finite-image prior mu",mu,"\nC",C,"\nell, power",ell,power)
print("weight-normalization log residual",uncertainty)

blur=z["cam_blur"]
dr=np.arange(-16,17)
def reflect(q):
    q=np.asarray(q)
    q=np.where(q<0,-q,q)
    return np.where(q>=64,126-q,q)
def axis_groups(offsets):
    groups={}
    for center in centers:
        n=len(offsets)
        va=((center+offsets>=0)&(center+offsets<64)).astype(float)
        xx=np.zeros((n,n,len(dr))); xy=xx.copy(); yy=xx.copy()
        for i,a in enumerate(offsets):
            for j,b in enumerate(offsets):
                if va[i]*va[j]==0: continue
                xx[i,j,int(a-b)+16]=1
                rb=reflect(center+b+np.arange(-5,6))
                ra=reflect(center+a+np.arange(-5,6))
                np.add.at(xy[i,j],(center+a-rb).astype(int)+16,blur)
                diff=(ra[:,None]-rb[None,:]).astype(int).ravel()
                np.add.at(yy[i,j],diff+16,(blur[:,None]*blur[None,:]).ravel())
        key=(xx.tobytes(),xy.tobytes(),yy.tobytes())
        if key not in groups: groups[key]=[0,va,xx,xy,yy]
        groups[key][0]+=1
    return list(groups.values())
gh=axis_groups(hc); gw=axis_groups(wc)
RG=np.exp(-(np.sqrt(dr[:,None]**2+dr[None,:]**2)/ell)**power)
def spatial(H,V):
    return np.einsum("ija,klb,ab->ikjl",H,V,RG,optimize=True).reshape(15,15)
sxx=np.zeros((15,15)); sxy=sxx.copy(); syy=sxx.copy(); syy2=sxx.copy()
for nh,vh,xh,ch,yh in gh:
    for nw,vw,xw,cw,yw in gw:
        weight=nh*nw/1024
        aa=spatial(xh,xw); ab=spatial(ch,cw); bb=spatial(yh,yw)
        sxx+=weight*aa; sxy+=weight*ab
        syy+=weight*bb; syy2+=weight*bb*bb
print("distinct height/width geometries",len(gh),len(gw))
print("camera scalar diagonal range",np.diag(syy).min(),np.diag(syy).max())
np.savez("/work/finite_prior.npz",mu=mu,C=C,ell=ell,power=power,
         uncertainty=uncertainty,variance=variances(fit.x),vm=vm,vp=vp,maskcov=maskcov,
         sxx=sxx,sxy=sxy,syy=syy,syy2=syy2)
