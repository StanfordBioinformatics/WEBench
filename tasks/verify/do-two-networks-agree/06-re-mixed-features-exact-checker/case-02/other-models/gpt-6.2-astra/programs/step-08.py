# WHY: Obtain layer-2 discrepancy extrema and witnesses by activation-region LPs, and compute weight-only downstream path coefficients for ranking.
exec(open('/work/pairs.py').read())
from itertools import product
from scipy.sparse import csr_matrix,vstack,hstack
# Network A's output is affine in g2 and g3. Obtain the direct and via-g3 coefficients for each g2.
g2offset=len(log[2]['hi']); g3offset=len(log[3]['hi'])
out=np.array(log[4]['Z']['A'][0],float)/log[4]['zd']
direct=out[g2offset:g3offset]
path=np.zeros((len(out)-g3offset,len(direct)))
for g,v in enumerate(out[g3offset:]):
    if not v: continue
    i=np.where((G['A'][2]==g)&(K['A'][2]==2))[0][0]
    path[g]=v*np.array(log[3]['Z']['A'][i,g2offset:],float)/(log[3]['zd']*S['A'][2,i])
# 'gain' = rms coefficient if relus of distinct g3 have independent equally likely switches (weight statistic only).
gain=np.sqrt((direct+.5*path.sum(axis=0))**2+.25*(path**2).sum(axis=0))
Pu=hstack((P,csr_matrix((m,1))),format='csr')
obj=np.zeros(16+m+1); obj[-1]=-1
extrema=[]
for ga,i,gb,j,r,nz in pairs:
    zd=log[2]['zd']
    a=np.array(Z2['A'][i],float)/(zd*S['A'][1,i])
    b=np.array(Z2['B'][j],float)*float(r)/(zd*S['A'][1,i])
    d=a[nz]-b[nz]
    ix=nz-17
    bests=[None,None]
    for active in product((False,True),repeat=len(nz)):
        ac=np.array(active)
        # Region: specified affine arguments of layer-1 g vars are >=0 (on) or <=0 (off).
        sgn=np.where(ac,-1,1)
        rows=sgn[:,None]*F[ix,1:]
        rhs=-sgn*F[ix,0]
        P_region=vstack((Pu,csr_matrix(np.c_[rows,np.zeros((len(nz),m+1))])),format='csr')
        affine=d[ac]@F[ix[ac]]
        for k,(z,f) in enumerate(((a,affine),(b,-affine))):
            # t <= the concave z, t <= the affine preactivation difference on this sign region.
            p=vstack((P_region,csr_matrix(np.r_[-z[1:],1.][None,:]),csr_matrix(np.r_[-f[1:],np.zeros(m),1.][None,:])),format='csr')
            lp=linprog(obj,A_ub=p,b_ub=np.r_[q,rhs,z[0],f[0]],bounds=bounds+[(None,None)],method='highs')
            if not lp.success:
                assert lp.status==2,lp.message
                continue
            if bests[k] is None or -lp.fun>bests[k][0]:
                bests[k]=(-lp.fun,lp.x[:16])
    for k,(v,x) in enumerate(bests):
        extrema.append((ga,k,v,gain[ga],x))
rank=sorted(extrema,key=lambda t:t[2]*t[3],reverse=True)
print("ranges of channel extrema times downstream rms gain:",np.percentile([v*s for _,_,v,s,_ in rank],[0,10,50,75,90,100]))
print("top channel extrema (A group, dir, magnitude, rms gain)")
for t in rank[:16]: print(t[:-1])
with open('/work/extrema.pkl','wb') as f: pickle.dump((rank,direct,path),f)
np.save('/work/top8.npy',np.array([np.clip(t[-1],-1,1) for t in rank[:8]]))
