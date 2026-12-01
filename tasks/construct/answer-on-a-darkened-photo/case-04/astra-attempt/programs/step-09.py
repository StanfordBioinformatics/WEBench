# WHY: Optimize a coefficient-tensor reconstruction objective computed solely from source weights.
from pathlib import Path
addition=r'''
def weighted_subset(C,Q,k,ridge=.01):
    C=(C+C.T)*.5
    R=C.copy(); chosen=[]
    for _ in range(k):
        d=np.maximum(np.diag(R),1e-14)
        gain=np.einsum("ij,ik,kj->j",R,Q,R,optimize=True)/d
        gain[chosen]=-np.inf
        j=int(np.argmax(gain)); chosen.append(j)
        u=R[:,j].copy()
        R-=np.outer(u,u)/d[j]
        R=(R+R.T)*.5
    ids=np.array(chosen,dtype=int)
    if k==0:
        return ids,np.zeros((len(C),0)),C.copy()
    Css=C[np.ix_(ids,ids)]
    P=C[:,ids]@np.linalg.pinv(Css+ridge*np.diag(np.maximum(np.diag(Css),1e-12)),rcond=1e-10)
    P[ids]=np.eye(k)
    R=C-P@C[ids]-C[:,ids]@P.T+P@Css@P.T
    return ids,P,(R+R.T)*.5

def coeff_channel_gram(A,H,K):
    return np.einsum("rip,rs,pq,sjq->ij",A.reshape(A.shape[0],A.shape[1],-1),
                     H,K,A.reshape(A.shape[0],A.shape[1],-1),optimize=True)

def encode_basis(A,C,H,K,r):
    G=coeff_channel_gram(A,H,K)
    root=psdroot(C)
    ev,V=np.linalg.eigh(root@G@root)
    directions=V[:,::-1][:,:r].T@np.linalg.pinv(root,rcond=1e-9)
    common=np.ones((1,C.shape[0]))
    B=np.vstack([common,directions-directions.min(1,keepdims=True)]) if r else common
    B/=np.maximum(np.linalg.norm(B,axis=1,keepdims=True),1e-12)
    rows=A.transpose(0,2,3,1).reshape(-1,C.shape[0])
    coeff=rows@C@B.T@np.linalg.pinv(B@C@B.T,rcond=1e-10)
    reconstructed=coeff@B
    E=(rows-reconstructed).reshape(A.shape[0],8,8,C.shape[0]).transpose(0,3,1,2)
    error=float(np.sum(coeff_channel_gram(E,H,K)*C))
    mapped=coeff.reshape(A.shape[0],8,8,r+1).transpose(0,3,1,2)
    return B,mapped,max(error,0)

def optimized_residual_factor(g,n,e):
    n=dict(n)
    B=(dc(Z["conv5_w"])@(g["D4"][:,None]*g["R4dc"]))@e["P3"]
    G=B@e["C3s"]@B.T
    B*=np.clip(np.sqrt(2*np.pi)*g["m5"]/np.sqrt(np.maximum(np.diag(G),1e-10)),.5,2)[:,None]
    G=B@e["C3s"]@B.T
    C5even=(np.pi/2-1)*g["m5"][:,None]*g["m5"][None,:]*(corr(G)**2)
    A5=adjoint(pool_coeff(Z["fc1_w"]*g["D6"]),Z["conv6_w"])
    A3=adjoint(A5*.5,Z["conv5_w"])
    A3*=g["D4"][None,:,None,None]
    A3=map_channels(adjoint(A3,g["R4"]),e["P3"])
    vd=g["V"]*g["DH"]
    H=vd.T@vd+np.diag(np.sum(g["V"]**2,axis=0)*g["DH"]*(1-g["DH"]))
    pos=positions(8,8)
    K3=spatial(pos,ell=1.5)
    K5=spatial(pos,ell=2.5)
    Q5=coeff_channel_gram(A5,H,K5)
    core_energy=float(np.sum(coeff_channel_gram(A3,H,K3)*e["C3s"]))
    even_energy=float(np.sum(Q5*C5even))
    table=[]; best=None
    for k in range(16):
        ids,P,R=weighted_subset(C5even,Q5,k)
        Anon=map_channels(A5,P)
        Acorr=A3-np.einsum("rihw,ij->rjhw",Anon*.5,B[ids],optimize=True)
        Blin,Alin,errlin=encode_basis(Acorr,e["C3s"],H,K3,15-k)
        erreven=max(float(np.sum(Q5*R)),0)
        loss=errlin+erreven
        table.append((k,errlin,erreven,loss))
        if best is None or loss<best[0]:
            best=(loss,k,ids,P,Blin,Alin,Anon)
    loss,k,i5,P5,Blin,Alin,Anon=best
    mu5=dc(Z["conv5_w"])@g["m4"]+Z["conv5_b"]
    Bnon=B[i5]; bnon=mu5[i5]-Bnon@e["m3s"]
    M=np.concatenate([Alin,Anon],axis=1).reshape(128,1024)
    c4=np.vstack([Blin,Bnon])[:,:,None,None]
    c4b=np.r_[np.zeros(16-k),bnon]
    baseline_channels=np.r_[Blin@e["m3s"],g["m5"][i5]]
    baseline=np.repeat(baseline_channels,64)
    hs=.6*np.sqrt(np.maximum(np.diag(g["GH"]),1e-12))*np.sqrt(g["DH"]*(1-g["DH"]))
    Ch=hs[:,None]*hs[None,:]*(corr(g["GH"])**2)
    ih,Ph,Rh=weighted_subset(Ch,g["V"].T@g["V"],38)
    Fnon=g["V"]@Ph
    L=(g["V"]*g["DH"])@M-(Fnon*g["DH"][ih])@M[ih]
    L-=L.mean(0,keepdims=True)
    minima=L[:9].min(1)
    linear_rows=np.vstack([L[:9]-minima[:,None],np.ones(1024)])
    Flin=np.zeros((10,10))
    Flin[:9,:9]=np.eye(9); Flin[9,:9]=-1
    Flin[:9,9]=minima; Flin[9,9]=-minima.sum()
    n.update(c4_w=c4,c4_b=c4b,
             f1_w=np.vstack([M[ih],linear_rows]),
             f1_b=np.r_[g["muH"][ih]-M[ih]@baseline,np.zeros(10)],
             f2_w=np.hstack([Fnon,Flin]),
             f2_b=g["vb"]+g["V"]@g["mh"]-Fnon@g["mh"][ih]-L@baseline)
    details=dict(conv5_ids=i5,head_ids=ih,nonlinear_c4_count=np.array(k),
                 allocation_objective=np.array(table),
                 core_metric_energy=np.array(core_energy),
                 even_metric_energy=np.array(even_energy),
                 retained_metric_fraction=np.array(1-loss/(core_energy+even_energy)),
                 head_even_residual_fraction=np.array(float(np.sum((g["V"].T@g["V"])*Rh)/
                                                            np.sum((g["V"].T@g["V"])*Ch))),
                 affine_encoding_error=np.array(np.linalg.norm(Flin@linear_rows-L)/np.linalg.norm(L)))
    return n,details
'''
with Path("/work/build_designs.py").open("a") as f: f.write(addition)
exec(Path("/work/build_designs.py").read_text())
g=dict(np.load("/work/geometry.npz"))
data=dict(np.load("/work/front_gram.npz"))
n={k:data[k] for k in ["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]}
e={k:data[k] for k in data if k not in n}
answer,details=optimized_residual_factor(g,n,e)
save_candidate("optimized_residual_factor",answer)
save_candidate("answer",answer)
np.savez("/work/final_design_details.npz",**details)
for k,v in details.items(): print(k,v)
Path("/work/submission_choice.txt").write_text(
    "Chosen before any EXECUTE: optimized_residual_factor. "
    "The only allocation selection used a weight-tensor contraction objective. "
    "No subsequent behavioral selection or fitting is permitted.\n")
