
import numpy as np
from scipy.linalg import cholesky, qr
from scipy.optimize import nnls, lsq_linear
from scipy.spatial.distance import cdist

def spatial_metric(x,y,first=False):
    d2=cdist(x,y,"sqeuclidean")
    if first:
        return .55+.30*np.exp(-d2/8.)+.15*np.exp(-d2/1.)
    return .15+.85*np.exp(-d2/(2*1.25**2))

def collapse_pool(A, first, channel_metric):
    n,c,k,_=A.shape
    lo=-(k//2)
    src=np.array([(i,j) for i in range(lo,lo+k+1) for j in range(lo,lo+k+1)])
    dst=np.array([(i,j) for i in [-1,0,1] for j in [-1,0,1]])
    shifted=np.zeros((n,4,c,k+1,k+1))
    for t,(i,j) in enumerate([(0,0),(0,1),(1,0),(1,1)]):
        shifted[:,t,:,i:i+k,j:j+k]=A
    shifted=shifted.reshape(n,4,c,-1)
    avg=shifted.mean(1)
    C=spatial_metric(src,src,first)
    P=spatial_metric(src,dst,first)@np.linalg.inv(spatial_metric(dst,dst,first)+1e-6*np.eye(9))
    dev=shifted-avg[:,None]
    dispersion=np.einsum("otip,ij,pq,otjq->o",dev,channel_metric,C,dev,optimize=True)/4
    delta=1.1887*np.sqrt(np.maximum(dispersion,0))
    reduced=np.einsum("oip,pq->oiq",avg,P).reshape(n,c,3,3)
    den=np.einsum("oip,ij,pq,ojq->o",avg,channel_metric,C,avg,optimize=True)
    num=np.einsum("oip,ij,pq,ojq->o",reduced.reshape(n,c,9),channel_metric,
                  spatial_metric(dst,dst,first),reduced.reshape(n,c,9),optimize=True)
    return reduced,delta,np.sqrt(np.maximum(num,0)/np.maximum(den,1e-12))

def sparse_decode(F,G,max_terms=3):
    D=np.zeros((len(F),len(G)))
    for i,row in enumerate(F):
        gn=np.linalg.norm(G,axis=1)
        rn=np.linalg.norm(row)
        cosine=(G@row)/(gn*max(rn,1e-12)+1e-12)
        eligible=np.flatnonzero(cosine>.40)
        if len(eligible)==0:
            eligible=np.array([int(np.argmax(cosine))])
        a=np.zeros(len(G))
        a[eligible]=nnls(np.vstack((G[eligible].T,gn[eligible][None,:])),
                         np.r_[row,rn],maxiter=1000)[0]
        ix=np.flatnonzero(a>1e-9)
        if len(ix)>max_terms:
            ix=np.argsort(a*np.linalg.norm(G,axis=1))[-max_terms:]
            a[:]=0
            a[ix]=nnls(np.vstack((G[ix].T,gn[ix][None,:])),np.r_[row,rn],maxiter=1000)[0]
        D[i]=a
    return D

def compress(A,b,m_in,m_out,importance,width,first=False,iterations=30):
    n,c,_,_=A.shape
    pos=np.array([(i,j) for i in [-1,0,1] for j in [-1,0,1]])
    Cs=spatial_metric(pos,pos,first)+1e-5*np.eye(9)
    if first:
        Cc=.95*np.ones((c,c))+.05*np.eye(c)
    else:
        Cc=np.diag(np.maximum(m_in,.04)**2)
    L=np.kron(cholesky(Cc+1e-8*np.eye(c),lower=True),cholesky(Cs,lower=True))
    centered_bias=b+A.sum((2,3))@m_in
    F=np.column_stack((A.reshape(n,-1)@L,centered_bias))
    p=importance*m_out**2/np.maximum(np.sum(F*F,axis=1),1e-12)
    p=p/np.mean(p)
    _,_,order=qr((F*np.sqrt(p[:,None])).T,pivoting=True,mode="economic")
    selected=order[:width]
    G0=F[selected].copy()
    G=G0.copy()
    target_norm=np.linalg.norm(G0,axis=1)
    for it in range(iterations):
        D=sparse_decode(F,G)
        gram=D.T@(p[:,None]*D)
        reg=.008*max(np.trace(gram)/width,1e-6)
        G=np.linalg.solve(gram+reg*np.eye(width),D.T@(p[:,None]*F)+reg*G0)
        scale=target_norm/np.maximum(np.linalg.norm(G,axis=1),1e-12)
        G*=scale[:,None]
    D=sparse_decode(F,G)
    err=np.linalg.norm(np.sqrt(p[:,None])*(F-D@G))/np.linalg.norm(np.sqrt(p[:,None])*F)
    stretch=(D@np.linalg.norm(G,axis=1))/np.maximum(np.linalg.norm(F,axis=1),1e-12)
    print("coefficient stretch",np.quantile(stretch,[0,.5,1]),flush=True)
    Aw=np.linalg.solve(L.T,G[:,:-1].T).T.reshape(width,c,3,3)
    bw=G[:,-1]-Aw.sum((2,3))@m_in
    ridge=.04*np.mean(np.sum(D*D,0))
    mn=lsq_linear(np.vstack((D*np.sqrt(p[:,None]),np.sqrt(ridge)*np.eye(width))),
                  np.r_[m_out*np.sqrt(p),np.sqrt(ridge)*m_out[selected]],
                  bounds=(.025,2.)).x
    return Aw,bw,D,mn,err,selected

def build_front():
    w=np.load("/work/source_weights.npz")
    centers=np.load("/work/weight_centers.npz")
    B=w["t2_b4_w"].copy()
    B[np.arange(96),np.arange(96),1,1]+=1
    F=w["t2_fc_w"][:,:96]+3*w["t2_fc_w"][:,96:]
    F-=F.mean(0)
    imp=[None]*4
    imp[3]=np.sum(F*F,axis=0)
    contracted=np.einsum("ko,oihw->kihw",F,B)
    imp[2]=np.sum(contracted*contracted,axis=(0,2,3))
    imp[1]=np.einsum("o,oihw->i",imp[2],w["t2_b3_w"]**2)
    imp[0]=np.einsum("o,oihw->i",imp[1],w["t2_b2_w"]**2)
    params={}; aux={}
    rgb=np.linalg.lstsq(w["t2_b1_w"].sum((2,3)),-w["t2_b1_b"],rcond=None)[0]
    Dprev=np.eye(3);mnprev=rgb.copy();morigprev=rgb.copy()
    aux["input_center"]=rgb
    for l,width in zip(range(1,4),[16,32,48]):
        A=w[f"t2_b{l}_w"];b=w[f"t2_b{l}_b"]
        m_out=centers[f"t2_b{l}_center"]
        if l==1:
            Cc=.95*np.ones((3,3))+.05*np.eye(3)
        else:
            Cc=np.diag(morigprev**2)
        # Pooling dispersion is a norm of shifted weight coefficients.
        _,delta,_=collapse_pool(A,l==1,Cc)
        delta=np.minimum(delta,.70*m_out)
        b=b+A.sum((2,3))@(morigprev-Dprev@mnprev)+delta
        A=np.einsum("oihw,ij->ojhw",A,Dprev)
        Cnew=(.95*np.ones((3,3))+.05*np.eye(3)) if l==1 else np.diag(mnprev**2)
        old_sum=A.sum((2,3))
        A,_,retention=collapse_pool(A,l==1,Cnew)
        b=b+(old_sum-A.sum((2,3)))@mnprev
        An,bn,D,mn,err,sel=compress(A,b,mnprev,m_out,imp[l-1],width,l==1)
        params[f"c{l}_w"]=An;params[f"c{l}_b"]=bn
        aux[f"D{l}"]=D;aux[f"m{l}"]=mn;aux[f"selected{l}"]=sel
        print("layer",l,"tensor relative error",err,
              "kernel norm retention",np.quantile(retention,[0,.5,1]),
              "pool shifts",np.quantile(delta,[0,.5,1]),
              "decoder row-sum",np.quantile(D.sum(1),[0,.5,1]),
              "new center",np.quantile(mn,[0,.5,1]),flush=True)
        Dprev=D;mnprev=mn;morigprev=m_out
    np.savez("/work/front.npz",**params)
    np.savez("/work/front_aux.npz",**aux)

if __name__=="__main__":
    build_front()
