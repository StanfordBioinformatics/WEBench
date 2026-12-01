# WHY: Form spatial convolution weight operators and measure their quadratic alignment
# with downstream class-weight directions. No image or hidden activation is evaluated.
import numpy as np
from scipy import sparse
W=np.load("/work/source_weights.npz")
def operator(w, pad, groups=1):
    no,ni,kh,kw=w.shape
    yy,xx=np.meshgrid(np.arange(8),np.arange(8),indexing="ij")
    rows=[]; cols=[]; vals=[]
    for o in range(no):
        g=o//(no//groups)
        for ky in range(kh):
            for kx in range(kw):
                iy=yy+ky-pad[0]; ix=xx+kx-pad[1]
                ok=(iy>=0)&(iy<8)&(ix>=0)&(ix<8)
                rr=o*64+(yy[ok]*8+xx[ok])
                pp=iy[ok]*8+ix[ok]
                for i in range(ni):
                    rows.append(rr); cols.append((g*ni+i)*64+pp)
                    vals.append(np.full(len(rr),w[o,i,ky,kx]))
    return sparse.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),
                             shape=(no*64,ni*groups*64))
O4=operator(W["conv4_w"],(1,1),4)
O5=operator(W["conv5_w"],(0,3))
O6=operator(W["conv6_w"],(3,0))
F=W["fc2_w"]; F=F-F.mean(0); H=W["fc1_w"]
yy,xx=np.meshgrid(np.arange(8)-3.5,np.arange(8)-3.5,indexing="ij")
pools={"uniform":np.ones((8,8)), "center":np.exp(-(xx**2+yy**2)/8),
       "centerwide":np.exp(-(xx**2+yy**2)/24)}
res={}
for pn,p in pools.items():
    p=p.ravel()/p.sum()
    for mode in ["signed","positive_fc2","half_positive","positive_backward"]:
        f=F if mode!="positive_fc2" else np.maximum(F,0)
        K=f@H
        if mode=="half_positive": K=np.where(K>0,K,.5*K)
        if mode=="positive_backward": K=np.maximum(K,0)
        D6=(K[:,:,None]*p[None,None,:]).reshape(16,-1)
        D5=D6@O6
        if mode=="half_positive": D5=np.where(D5>0,D5,.5*D5)
        if mode=="positive_backward": D5=np.maximum(D5,0)
        D4=D5@O5
        if mode=="half_positive": D4=np.where(D4>0,D4,.5*D4)
        if mode=="positive_backward": D4=np.maximum(D4,0)
        D4=D4-D4.mean(0)
        norms=(D4**2).sum(1)
        Q=((D4@O4)*D4).sum(1)/norms
        print(pn,mode,"Q",np.round(Q,3),"lowest",np.argsort(Q)[:6])
        res[pn+"_"+mode]=D4
np.savez("/work/spatial_directions.npz",**res)
sparse.save_npz("/work/O4.npz",O4)
sparse.save_npz("/work/O5.npz",O5)
sparse.save_npz("/work/O6.npz",O6)
