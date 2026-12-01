# WHY: Construct GRUs by balanced truncation of the shared weight-derived subsystem; summarize EXECUTE measurements without fitting.
import numpy as np, scipy.linalg as la, json
d=np.load('/work/sources.npz');ix=np.load('/work/indices.npz')
sh=np.load('/work/shared_linear.npz');stats=np.load('/work/reduction_stats.npz')
M,U,b,Q=[sh[k] for k in ['M','U','b','Q']]
C=stats['C']
def root(P):
    e,v=la.eigh((P+P.T)/2)
    return v*np.sqrt(np.maximum(e,0))
def construct(name,P,Cmetric,use_future=True):
    R=la.solve_discrete_lyapunov(M.T,Cmetric.T@Cmetric) if use_future else Cmetric.T@Cmetric
    L,J=root(P),root(R)
    u,hsv,vh=la.svd(J.T@L)
    T=L@vh.T[:,:14]@np.diag(1/np.sqrt(hsv[:14]))
    S=np.diag(1/np.sqrt(hsv[:14]))@u[:,:14].T@J.T
    Mr,Ur,br=S@M@T,S@U,S@b
    H=44;scale=1e-4
    wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H))
    bi=np.zeros((3,H)); bh=np.zeros((3,H))
    V=np.zeros((8,H));c=np.r_[d['A_c'],d['B_c']]
    bi[0,:14]=40;bi[1,:14]=-40
    wi[2,:14]=scale*Ur;wh[2,:14,:14]=Mr;bi[2,:14]=scale*br
    lift=Q@T/scale
    offset=14;lstart=0
    for p,ystart in [('A',0),('B',4)]:
        nn=ix[p+'_non'];ll=ix[p+'_lin'];nr=len(nn);lr=len(ll)
        new=np.arange(offset,offset+nr)
        pwi=d[p+'_W_ih'].reshape(3,64,8);pwh=d[p+'_W_hh'].reshape(3,64,64)
        pbi=d[p+'_b_ih'].reshape(3,64);pbh=d[p+'_b_hh'].reshape(3,64)
        wi[:,new]=pwi[:,nn];bi[:,new]=pbi[:,nn];bh[:,new]=pbh[:,nn]
        for g in range(3):
            wh[g][np.ix_(new,new)]=pwh[g][np.ix_(nn,nn)]
            wh[g][np.ix_(new,np.arange(14))]=pwh[g][np.ix_(nn,ll)]@lift[lstart:lstart+lr]
        V[ystart:ystart+4,:14]=d[p+'_V'][:,ll]@lift[lstart:lstart+lr]
        V[ystart:ystart+4,offset:offset+nr]=d[p+'_V'][:,nn]
        lstart+=lr;offset+=nr
    net=dict(W_ih=wi.reshape(132,8),W_hh=wh.reshape(132,44),
             b_ih=bi.reshape(132),b_hh=bh.reshape(132),V=V,c=c)
    np.savez('/work/'+name+'.npz',**net)
    np.savez('/work/'+name+'_design.npz',T=T,S=S,Mr=Mr,Ur=Ur,br=br,lift=lift,hsv=hsv)
    print(name,'smallest metric singular values',hsv[-3:],'radius',max(abs(la.eigvals(Mr))),
          'max weight',max(np.max(np.abs(v)) for v in net.values()))
construct('merge_white',stats['P'],C)
construct('merge_colored',stats['Pcol'],C)
Cout=C.copy();Cout[48:52]*=4;Cout[94:98]*=4
construct('merge_output',stats['Pcol'],Cout)
construct('merge_instant',stats['Pcol'],C,use_future=False)
p=np.load('/work/pass_1.npz')
print('EXECUTE keys',p.files)
for name in ['A','B']:
    h=p[name+'__state'];ng=p[name+'__new_gate'];l=ix[name+'_lin']
    y=p[name+'__outputs']
    print(name,'linear state RMS/max',np.sqrt(np.mean(h[:,:,l]**2)),np.max(abs(h[:,:,l])),
          'linear candidate RMS/max',np.sqrt(np.mean(ng[:,:,l]**2)),np.max(abs(ng[:,:,l])))
    print(name,'output total centered RMS',np.sqrt(np.sum((y-y.mean(axis=(0,1)))**2)/np.prod(y.shape[:2])))
