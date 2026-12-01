# WHY: Integrate uncertainty in the bounded sensor equations using only supplied means/covariances, without evaluating any network.
import numpy as np
from scipy.special import gammainc, gammaincc, gammaincinv, gammainccinv, ndtri
from scipy.integrate import cumulative_trapezoid
from scipy.stats import qmc
D=np.load("/work/source_arrays.npz"); M=np.load("/work/moments.npz")
C,S,m=M["C"],M["S"],M["m"]
mu=D["mu"]; pairs=D["planes"].astype(int)
n=64; shape=n-1; lim=4*np.pi/9
Q=np.linalg.inv(D["P"])
K=np.linalg.inv(C); Kblock=np.zeros((12,12))
wlo,whi=np.exp(-.8),np.exp(.8)
grid=np.linspace(-lim,lim,40001)
ct,st=np.cos(grid),np.sin(grid)
Rt=np.empty((len(grid),2,2))
Rt[:,0,0]=ct; Rt[:,0,1]=st; Rt[:,1,0]=-st; Rt[:,1,1]=ct
tables=[]
for b,ij in enumerate(pairs):
    cb=C[np.ix_(ij,ij)]; sb=S[np.ix_(ij,ij)]
    kb=np.linalg.inv(cb); Kblock[np.ix_(ij,ij)]=kb
    val=np.einsum("ij,nji->n",kb,Rt@sb@Rt.transpose(0,2,1))
    rate=n*val/2
    flo=gammainc(shape,rate*wlo); fhi=gammainc(shape,rate*whi)
    slo=gammaincc(shape,rate*wlo); shi=gammaincc(shape,rate*whi)
    delta=np.where(fhi<.5,fhi-flo,slo-shi)
    logden=-shape*np.log(rate)+np.log(np.maximum(delta,1e-300))
    den=np.exp(logden-logden.max())
    cdf=np.r_[0,cumulative_trapezoid(den,grid)]
    cdf/=cdf[-1]
    unique=np.r_[True,np.diff(cdf)>0]
    tables.append((cdf[unique],grid[unique],kb,sb))
Kdiff=K-Kblock
saved_v=[]; saved_h=[]; saved_lw=[]; saved_rep=[]
all_counts=[]
for rep in range(2):
    engine=qmc.Sobol(24,scramble=True,seed=8128+rep)
    U=engine.random_base2(18)
    accepted=0
    for start in range(0,len(U),8192):
        u=U[start:start+8192]; nb=len(u)
        v=np.empty((nb,12))
        A=np.zeros((nb,12,12)); B=np.zeros_like(A)
        for b,ij in enumerate(pairs):
            cdf,tg,kb,sb=tables[b]
            t=np.interp(u[:,b],cdf,tg)
            ct,st=np.cos(t),np.sin(t)
            rt=np.empty((nb,2,2))
            rt[:,0,0]=ct; rt[:,0,1]=st; rt[:,1,0]=-st; rt[:,1,1]=ct
            val=np.einsum("ij,nji->n",kb,rt@sb@rt.transpose(0,2,1))
            rate=n*val/2
            flo=gammainc(shape,rate*wlo); fhi=gammainc(shape,rate*whi)
            slo=gammaincc(shape,rate*wlo); shi=gammaincc(shape,rate*whi)
            usecdf=fhi<.5
            pr=np.where(usecdf,flo+u[:,6+b]*(fhi-flo),slo-u[:,6+b]*(slo-shi))
            ww=np.empty(nb)
            ww[usecdf]=gammaincinv(shape,pr[usecdf])/rate[usecdf]
            ww[~usecdf]=gammainccinv(shape,pr[~usecdf])/rate[~usecdf]
            l=-.5*np.log(ww); v[:,b]=t; v[:,6+b]=l
            for i in range(2):
                for j in range(2):
                    B[:,ij[i],ij[j]]=np.exp(-l)*rt[:,i,j]
                    A[:,ij[i],ij[j]]=np.exp(l)*rt[:,j,i]
        h=ndtri(np.clip(u[:,12:],1e-15,1-1e-15))@Q.T/np.sqrt(n)
        beta=m-np.einsum("nij,nj->ni",A,mu+h)
        accept=np.all(np.abs(beta)<=1.5,axis=1)
        T=B@S@B.transpose(0,2,1)
        lw=-n/2*np.einsum("ij,nji->n",Kdiff,T)
        saved_v.append(v[accept]); saved_h.append(h[accept]); saved_lw.append(lw[accept])
        saved_rep.append(np.full(accept.sum(),rep,dtype=np.int8))
        accepted+=accept.sum()
    all_counts.append(accepted)
v=np.concatenate(saved_v); h=np.concatenate(saved_h); lw=np.concatenate(saved_lw); rep=np.concatenate(saved_rep)
weight=np.exp(lw-lw.max()); weight/=weight.sum()
np.savez("/work/sensor_posterior.npz",v=v,h=h,logw=lw,rep=rep)
np.set_printoptions(precision=6,suppress=True)
print("accepted by replicate:",all_counts,"of",2**18,"each")
print("importance effective sample size:",1/(weight@weight))
print("log weight range:",lw.min(),lw.max())
for k in range(2):
    ix=(rep==k); wk=weight[ix]/weight[ix].sum()
    print("replicate",k,"angle mean(deg):",np.degrees(wk@v[ix,:6]))
    print("replicate",k,"log-gain mean:",wk@v[ix,6:])
vm=weight@v; vs=np.sqrt(weight@((v-vm)**2))
print("posterior angle mean(deg):",np.degrees(vm[:6]))
print("posterior angle sd(deg):",np.degrees(vs[:6]))
print("posterior log-gain mean:",vm[6:])
print("posterior log-gain sd:",vs[6:])
print("posterior source mean deviation:",weight@h)
