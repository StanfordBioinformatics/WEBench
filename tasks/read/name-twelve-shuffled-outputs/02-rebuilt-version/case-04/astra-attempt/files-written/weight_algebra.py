
import numpy as np
def adjoint(v,k,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    N,OC,H,W=v.shape
    IC,IH,IW=shape
    kh,kw=k.shape[-2:]
    z=np.zeros((N,IC,IH,IW))
    og=OC//groups; ig=IC//groups
    for y in range(kh):
      yi=np.arange(H)*stride-pad[0]+y*dilation
      vy=np.where((yi>=0)&(yi<IH))[0]
      for x in range(kw):
        xi=np.arange(W)*stride-pad[1]+x*dilation
        vx=np.where((xi>=0)&(xi<IW))[0]
        if not len(vy) or not len(vx): continue
        for g in range(groups):
          vs=v[:,g*og:(g+1)*og][:,:,vy][:,:,:,vx]
          out=np.einsum("nohw,oi->nihw",vs,k[g*og:(g+1)*og,:,y,x],optimize=True)
          for jj,j in enumerate(vy):
            z[:,g*ig:(g+1)*ig,yi[j],xi[vx]]+=out[:,:,jj]
    return z
def whiten(k,ridge):
    flat=k.reshape(k.shape[0],-1)
    G=flat@flat.T
    reg=ridge*np.trace(G)/len(G)
    return np.linalg.solve(G+reg*np.eye(len(G)),flat).reshape(k.shape)
