# WHY: Refine the weight-factorization mechanism to discourage cancellation and excessive fixed pooling offsets.
from pathlib import Path
p=Path("/work/build_front.py")
s=p.read_text()
s=s.replace('def sparse_decode(F,G,max_terms=4):','def sparse_decode(F,G,max_terms=3):')
s=s.replace('''        a=nnls(G.T,row,maxiter=1000)[0]
        ix=np.flatnonzero(a>1e-9)''','''        gn=np.linalg.norm(G,axis=1)
        rn=np.linalg.norm(row)
        cosine=(G@row)/(gn*max(rn,1e-12)+1e-12)
        eligible=np.flatnonzero(cosine>.40)
        if len(eligible)==0:
            eligible=np.array([int(np.argmax(cosine))])
        a=np.zeros(len(G))
        a[eligible]=nnls(np.vstack((G[eligible].T,gn[eligible][None,:])),
                         np.r_[row,rn],maxiter=1000)[0]
        ix=np.flatnonzero(a>1e-9)''')
s=s.replace('a[ix]=nnls(G[ix].T,row,maxiter=1000)[0]',
            'a[ix]=nnls(np.vstack((G[ix].T,gn[ix][None,:])),np.r_[row,rn],maxiter=1000)[0]')
s=s.replace('''    p=importance/np.mean(importance)''','''    p=importance*m_out**2/np.maximum(np.sum(F*F,axis=1),1e-12)
    p=p/np.mean(p)''')
s=s.replace('''    err=np.linalg.norm(np.sqrt(p[:,None])*(F-D@G))/np.linalg.norm(np.sqrt(p[:,None])*F)''','''    err=np.linalg.norm(np.sqrt(p[:,None])*(F-D@G))/np.linalg.norm(np.sqrt(p[:,None])*F)
    stretch=(D@np.linalg.norm(G,axis=1))/np.maximum(np.linalg.norm(F,axis=1),1e-12)
    print("coefficient stretch",np.quantile(stretch,[0,.5,1]),flush=True)''')
s=s.replace('''        _,delta,_=collapse_pool(A,l==1,Cc)
        b=b+A.sum''','''        _,delta,_=collapse_pool(A,l==1,Cc)
        delta=np.minimum(delta,.70*m_out)
        b=b+A.sum''')
# Preserve the first all-weight construction, then build the revised one.
for name in ["front.npz","front_aux.npz"]:
    q=Path("/work/"+name)
    q.rename("/work/v1_"+name)
p.write_text(s)
exec(compile(s,str(p),"exec"),{"__name__":"__main__"})
