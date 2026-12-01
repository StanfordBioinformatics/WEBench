# WHY: Allocate dense rectifiers between conv6 and head residuals using only coefficient tensors and polynomial weight kernels.
from pathlib import Path
base=Path("/work/build_designs.py").read_text()
start=base.index("def optimized_residual_factor(")
end=base.find("\ndef ",start+4)
fun=base[start:end if end>=0 else None]
fun=fun.replace("def optimized_residual_factor(","def optimized_residual_internal(")
fun=fun.replace("return n,details",
'''return n,details,dict(Blin=Blin,Bnon=Bnon,P5=P5,i5=i5,
                          C5even=C5even,M=M,baseline=baseline)''')
extra=r'''
def whiten_coeff(A,Croot,Kroot):
    F=np.einsum("rip,ij,pq->rjq",A.reshape(A.shape[0],A.shape[1],-1),
                Croot,Kroot,optimize=True)
    return F.reshape(A.shape[0],-1)

def dense_residual_allocation(g,n,e):
    initial,details,it=optimized_residual_internal(g,n,e)
    Blin=it["Blin"]; Bnon=it["Bnon"]; P5=it["P5"]; i5=it["i5"]
    nl=len(Blin); M=it["M"]; baseline=it["baseline"]
    # Fixed nine-cell quadrature for the 8x8 lattice; these are coefficient
    # locations, not network inputs or activation samples.
    locations=[(y,x) for y in [1,4,6] for x in [1,4,6]]
    one=np.array([3,2,3],float)/8
    quadrature=np.outer(one,one).ravel()
    channels=np.repeat(np.arange(128),9)
    count=len(channels)
    A0=np.zeros((count,128,8,8))
    for c in range(128):
        for p,(y,x) in enumerate(locations):
            A0[9*c+p,c,y,x]=1
    A5=adjoint(A0,Z["conv6_w"])
    del A0
    A3=adjoint(A5*.5,Z["conv5_w"])
    A3*=g["D4"][None,:,None,None]
    A3=source_to_front(adjoint(A3,g["R4"]),e)
    Anon=map_channels(A5,P5)
    Acorr=A3-np.einsum("rihw,ij->rjhw",Anon*.5,Bnon,optimize=True)
    rows=Acorr.transpose(0,2,3,1).reshape(-1,48)
    coeff=rows@e["C3s"]@Blin.T@np.linalg.pinv(Blin@e["C3s"]@Blin.T,rcond=1e-10)
    Alin=coeff.reshape(count,8,8,nl).transpose(0,3,1,2)
    M6tensor=np.concatenate([Alin,Anon],axis=1)
    V3=np.vstack([Blin,.5*Bnon])
    At3=map_channels(M6tensor,V3)
    At5=np.zeros_like(A5)
    At5[:,i5]=M6tensor[:,nl:]
    R3=psdroot(e["C3s"]); R5=psdroot(it["C5even"])
    K3=psdroot(spatial(positions(8,8),ell=1.5))
    K5=psdroot(spatial(positions(8,8),ell=2.5))
    F3s=whiten_coeff(A3,R3,K3); F3t=whiten_coeff(At3,R3,K3)
    F5s=whiten_coeff(A5,R5,K5); F5t=whiten_coeff(At5,R5,K5)
    Gs=F3s@F3s.T+F5s@F5s.T
    Gt=F3t@F3t.T+F5t@F5t.T
    Gx=F3s@F3t.T+F5s@F5t.T
    mu=np.einsum("rihw,i->r",A5,g["m5"])+Z["conv6_b"][channels]
    del F3s,F3t,F5s,F5t,At3,At5,A3,A5,Acorr,rows
    sigma_source=np.sqrt(2*np.pi)*g["m6"][channels]
    sigma_target0=np.sqrt(np.maximum(np.diag(Gt),1e-12))
    gains=np.clip(sigma_source/sigma_target0,.5,2)
    M6=M6tensor.reshape(count,1024)*gains[:,None]
    sigma_target=sigma_target0*gains
    ms,ds=smooth_coeff(mu,np.sqrt(2/np.pi)*sigma_source)
    mt,dt=smooth_coeff(mu,np.sqrt(2/np.pi)*sigma_target)
    ss=.6*sigma_source*np.sqrt(ds*(1-ds))
    st=.6*sigma_target*np.sqrt(dt*(1-dt))
    r=Gx/np.sqrt(np.maximum(np.diag(Gs),1e-12)[:,None]*np.maximum(np.diag(Gt),1e-12)[None,:])
    Cs=ss[:,None]*ss[None,:]*(corr(Gs)**2)
    Ct=st[:,None]*st[None,:]*(corr(Gt)**2)
    Cx=ss[:,None]*st[None,:]*np.clip(r,-1,1)**2
    F6=np.repeat(g["L6"],9,axis=1)*np.tile(quadrature,128)[None,:]
    Sout=F6@Cs@F6.T
    Xout=F6@Cx
    hs=.6*np.sqrt(np.maximum(np.diag(g["GH"]),1e-12))*np.sqrt(g["DH"]*(1-g["DH"]))
    Ch=hs[:,None]*hs[None,:]*(corr(g["GH"])**2)
    Qh=g["V"].T@g["V"]
    table=[]; best=None
    for k6 in range(39):
        kh=38-k6
        ih,Ph,Rh=weighted_subset(Ch,Qh,kh)
        if k6:
            i6,Fout=target_subset(Sout,Ct,Xout,np.eye(10),k6)
            R6=Sout-Fout@Xout[:,i6].T-Xout[:,i6]@Fout.T+Fout@Ct[np.ix_(i6,i6)]@Fout.T
        else:
            i6=np.array([],dtype=int); Fout=np.zeros((10,0)); R6=Sout
        eh=max(float(np.sum(Qh*Rh)),0)
        e6=max(float(np.trace(R6)),0)
        table.append((k6,kh,eh,e6,eh+e6))
        if best is None or eh+e6<best[0]:
            best=(eh+e6,k6,ih,Ph,i6,Fout)
    _,k6,ih,Ph,i6,Fout=best
    Fh=g["V"]@Ph
    L=(g["V"]*g["DH"])@M
    L-=(Fh*g["DH"][ih])@M[ih]
    L-=(Fout*dt[i6])@M6[i6]
    L-=L.mean(0,keepdims=True)
    minima=L[:9].min(1)
    linear_rows=np.vstack([L[:9]-minima[:,None],np.ones(1024)])
    Flin=np.zeros((10,10)); Flin[:9,:9]=np.eye(9); Flin[9,:9]=-1
    Flin[:9,9]=minima; Flin[9,9]=-minima.sum()
    initial.update(
        f1_w=np.vstack([M[ih],M6[i6],linear_rows]),
        f1_b=np.r_[g["muH"][ih]-M[ih]@baseline,mu[i6]-M6[i6]@baseline,np.zeros(10)],
        f2_w=np.hstack([Fh,Fout,Flin]),
        f2_b=g["vb"]+g["V"]@g["mh"]-Fh@g["mh"][ih]-Fout@mt[i6]-L@baseline)
    details.update(
        dense_allocation_objective=np.array(table),
        dense_conv6_count=np.array(k6),dense_head_count=np.array(len(ih)),
        conv6_dictionary_ids=i6,head_ids=ih,
        conv6_dictionary_channels=channels[i6],
        conv6_dictionary_positions=np.array(locations)[i6%9],
        affine_encoding_error=np.array(np.linalg.norm(Flin@linear_rows-L)/np.linalg.norm(L)))
    return initial,details
'''
Path("/work/build_dense_design.py").write_text(
    'from pathlib import Path\nexec(Path("/work/build_metric_design.py").read_text())\n'+fun+"\n"+extra)
exec(Path("/work/build_dense_design.py").read_text())
g=dict(np.load("/work/geometry_metric.npz"))
data=dict(np.load("/work/front_metric_spatial.npz"))
keys=["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]
n={k:data[k] for k in keys}; e={k:data[k] for k in data if k not in keys}
answer,details=dense_residual_allocation(g,n,e)
mean=WM["mean"]; cov=input_metric(np.zeros((1,2)))
alpha=1+.5*mean; beta=-1+.25*(np.diag(cov)-mean*mean)
raw=answer["c1_w"].copy()
answer["c1_w"]=raw*alpha[None,:,None,None]
answer["c1_b"]=Z["conv1_b"][e["i1"]]+dc(raw,64)@beta
save_candidate("mixed_dense_residual_factor",answer)
print("Dense budget table (conv6, head, head error, conv6 error, total):")
print(np.round(details["dense_allocation_objective"],6))
for key in ["nonlinear_c4_count","dense_conv6_count","dense_head_count","affine_encoding_error"]:
    print(key,details[key])
print("Selected conv6 channels",details["conv6_dictionary_channels"])
print("Selected conv6 coefficient locations",details["conv6_dictionary_positions"])
save_candidate("answer",answer)
details.update(darkening_alpha=alpha,darkening_beta=beta)
np.savez("/work/final_design_details.npz",**details)
Path("/work/submission_choice.txt").write_text(
    "Chosen before any EXECUTE: mixed_dense_residual_factor. "
    "All selections and allocations used only weight-Gram/coefficient objectives. "
    "No subsequent behavioral selection or fitting is permitted.\n")
