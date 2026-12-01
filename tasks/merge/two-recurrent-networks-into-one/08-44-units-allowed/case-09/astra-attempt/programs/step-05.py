# WHY: Construct reduced GRUs by balanced truncation of weight-derived matrices, and compare only algebraic covariance/error estimates.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, block_diag, svd
D=np.load('/work/sources.npz'); L=np.load('/work/linear_analysis.npz'); J=np.load('/work/joint.npz')
m,n,b,U=J['m'],J['n'],J['b'],J['U']
np.set_printoptions(precision=6,suppress=True,linewidth=180)
def covgram(a,bb,covs):
    ss=bb@covs[0]@bb.T
    ap=np.eye(len(a))
    for k in range(1,len(covs)):
        ap=ap@a
        v=ap@bb@covs[k]@bb.T
        ss+=v+v.T
    return solve_discrete_lyapunov(a,ss)
def biasgram(a,bb,rho=.99):
    db=np.linalg.solve(np.eye(len(a))-rho*a,bb)
    s=np.outer(bb,bb)+rho*(np.outer(a@db,bb)+np.outer(bb,a@db))
    return solve_discrete_lyapunov(a,s)
def build(tr,tl,path):
    ar=tl@m@tr; nr=tl@n; br=tl@b
    lift=U@tr
    H=44; s=1e-5
    wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H)); bi=np.zeros((3,H)); bh=np.zeros((3,H))
    vo=np.zeros((8,H)); co=np.r_[D['A_c'],D['B_c']].copy()
    wi[2,30:]=2*s*nr; wh[2,30:,30:]=4*ar-2*np.eye(14); bi[2,30:]=2*s*br
    off=0; lo=0
    for j,p in enumerate(['A','B']):
        core=L[p+'_core']; lin=L[p+'_lin']; k=len(core); l=len(lin)
        ir=D[p+'_W_ih'].reshape(3,64,8); rr=D[p+'_W_hh'].reshape(3,64,64)
        wi[:,off:off+k,:]=ir[:,core,:]
        bi[:,off:off+k]=D[p+'_b_ih'].reshape(3,64)[:,core]
        bh[:,off:off+k]=D[p+'_b_hh'].reshape(3,64)[:,core]
        for g in range(3):
            wh[g,off:off+k,off:off+k]=rr[g][np.ix_(core,core)]
            wh[g,off:off+k,30:]=rr[g][np.ix_(core,lin)]@lift[lo:lo+l]/s
        vo[4*j:4*j+4,off:off+k]=D[p+'_V'][:,core]
        vo[4*j:4*j+4,30:]=D[p+'_V'][:,lin]@lift[lo:lo+l]/s
        off+=k; lo+=l
    np.savez(path,W_ih=wi.reshape(132,8),W_hh=wh.reshape(132,44),
             b_ih=bi.ravel(),b_hh=bh.ravel(),V=vo,c=co)
    return ar,nr,br,lift
results=[]; info={}
for bias_weight in [0.1,1.,10.]:
    for out_weight in [1.,3.,10.]:
        # Gate sensitivities are fixed design weights, not measured activations.
        weights=[]
        for p in ['A','B']:
            k=len(L[p+'_core'])
            weights.extend([.5]*k+[.5]*k+[1.]*k+[out_weight]*4)
        c=J['c']*np.array(weights)[:,None]
        p=J['Pcolor']+bias_weight*J['Pbias']
        q=solve_discrete_lyapunov(m.T,c.T@c)
        ep,up=np.linalg.eigh((p+p.T)/2)
        eq,uq=np.linalg.eigh((q+q.T)/2)
        lp=up*np.sqrt(np.maximum(ep,0))
        lq=uq*np.sqrt(np.maximum(eq,0))
        v,hs,wt=svd(lq.T@lp)
        tr=lp@wt.T[:,:14]/np.sqrt(hs[:14])
        tl=(v[:,:14]/np.sqrt(hs[:14])).T@lq.T
        name=f'reduced_b{bias_weight:g}_o{out_weight:g}'
        ar,nr,br,lift=build(tr,tl,'/work/'+name+'.npz')
        ae=block_diag(m,ar); be=np.vstack([n,nr]); de=np.r_[b,br]
        ce=np.hstack([J['c'],-J['c']@tr])
        pe=covgram(ae,be,J['cov']); pb=biasgram(ae,de)
        err=np.maximum(np.diag(ce@pe@ce.T),0)
        berr=np.maximum(np.diag(ce@pb@ce.T),0)
        # A fixed output-focused criterion for choosing among the weight-only constructions.
        score=0.; off=0; report=[]
        for pn in ['A','B']:
            k=len(L[pn+'_core'])
            w=np.r_[np.full(k,.5),np.full(k,.5),np.ones(k),np.full(4,3.)]
            es=err[off:off+3*k+4]; bs=berr[off:off+3*k+4]
            score+=np.sum(w*w*(es+bs))
            report.append((np.sqrt(es[:3*k].sum()),np.sqrt(es[3*k:].sum()),
                           np.sqrt(bs[:3*k].sum()),np.sqrt(bs[3*k:].sum())))
            off+=3*k+4
        print(name,'score',score,'max pole',max(abs(np.linalg.eigvals(ar))),
              'tail HSV',hs[-2:], 'A/B (gate,out,biasgate,biasout) rms',report)
        results.append((score,name))
        info[name+'_tr']=tr; info[name+'_tl']=tl
best=min(results)
print('WEIGHT-ONLY SELECTED:',best)
import shutil,json
shutil.copyfile('/work/'+best[1]+'.npz','/work/answer.npz')
np.savez('/work/reductions.npz',**info)
with open('/work/selection.json','w') as f:json.dump({'best':best,'results':results,'criterion':'colored covariance plus rho=.99 bias, r/z=.5,n=1,output=3; weight matrices only'},f)
