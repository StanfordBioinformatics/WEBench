# WHY: Build a second, explicitly specified weight-only design. Its last filter
# bank combines two complementary affine folds; no network behavior is used.
import sys, pickle, numpy as np
sys.path.insert(0,"/work")
from compress_weights import *
with open("/work/weight_preprocess.pkl","rb") as f: models=pickle.load(f)
for j,m in enumerate(models):
    fw1=np.asarray(W[f"m{j}_fc1_w"])
    fb1=np.asarray(W[f"m{j}_fc1_b"])
    fw2=np.array(W[f"m{j}_fc2_w"])
    fb2=np.array(W[f"m{j}_fc2_b"])
    fw2-=fw2.mean(axis=0,keepdims=True)
    fb2-=fb2.mean()
    center=fw1@m["mu"][6]+fb1
    width=1.5*np.mean(m["mu"][6])*np.linalg.norm(fw1,axis=1)
    ref=.5*(center+np.sqrt(center**2+width**2+1e-20))
    head_tail=np.einsum("ao,oihw->aihw",fw1,m["tail"],optimize=True)*np.sqrt(.5-1/(2*np.pi))
    m["branches"]=[
        dict(tail=m["tail"],center=m["tail_center"],ref=m["mu"][6],
             fc=m["head"],fb=m["head_b"],mix=.5),
        dict(tail=head_tail,center=center,ref=ref,fc=fw2,fb=fb2,mix=.5)]
    sal3=np.zeros(96)
    for branch in m["branches"]:
        branch["sal"]=np.sum(branch["fc"]**2,axis=0)+1e-12
        sal3+=branch["mix"]*np.einsum("oihw,o->i",branch["tail"]**2,branch["sal"],optimize=True)
    m["sal"][3]=sal3
    m["sal"][2]=np.einsum("oihw,o->i",m["w"][3]**2,sal3,optimize=True)
    m["sal"][1]=np.einsum("oihw,o->i",m["w"][2]**2,m["sal"][2],optimize=True)
with open("/work/hybrid_preprocess.pkl","wb") as f:pickle.dump(models,f)

code=r'''
def build_hybrid(models,seed=11,sparsity=3,steps=12):
    result={}; details={}; dprev=None
    sizes={1:16,2:32,3:48,4:64}
    rhos={1:.8,2:.65,3:.5,4:.35}
    for layer in range(1,5):
        filters=[]; centers=[]; imp=[]; counts=[]; entries=[]
        for j,m in enumerate(models):
            if layer==1:
                k=np.zeros((32,3,5,5)); k[:,:,1:4,:]=m["w"][1]
                center=m["b"][1].copy()
                ref=m["mu"][1]; sens=m["sal"][1]
                items=[(k,center,ref,sens,None)]
            elif layer in (2,3):
                source=m["w"][layer]
                n,stride,dil=(32,2,1) if layer==2 else (16,1,2)
                center=m["b"][layer]+dc(source,cov2(n,source.shape[2:],stride,dil))@m["mu"][layer-1]
                k=squash_spatial(source,n,stride,dil)
                k=np.einsum("oihw,ik->okhw",k*m["mu"][layer-1][None,:,None,None],dprev[j],optimize=True)
                ref=m["mu"][layer]; sens=m["sal"][layer]
                items=[(k,center,ref,sens,None)]
            else:
                items=[]
                for branch in m["branches"]:
                    k=np.einsum("oihw,ik->okhw",branch["tail"]*m["mu"][3][None,:,None,None],dprev[j],optimize=True)
                    items.append((k,branch["center"],branch["ref"],
                                  branch["sal"]*branch["mix"],branch))
            for k,center,ref,sens,branch in items:
                filters.append(k/ref[:,None,None,None])
                centers.append(center/ref)
                imp.append(sens*ref**2);counts.append(len(ref))
                entries.append((j,branch))
        filt=np.concatenate(filters); cent=np.concatenate(centers)
        importance=np.concatenate(imp)
        f,info=metric_encode(filt,cent,rhos[layer],rgb=(layer==1))
        basis,d,stats=factor_filters(f,importance,sizes[layer],seed+layer*100,sparsity,steps)
        w,delta=metric_decode(basis,info)
        if layer==1: b=delta
        else:
            n,stride=(32,2) if layer==2 else ((16,1) if layer==3 else (8,1))
            b=delta-dc(w,cov2(n,w.shape[2:],stride))@np.ones(w.shape[1])
        result[f"c{layer}_w"]=w;result[f"c{layer}_b"]=b
        dprev=np.split(d,np.cumsum(counts)[:-1],axis=0)
        stats.update(dict(basis_metric_norm=np.linalg.norm(basis,axis=1),
                          decoder_row_sums=d.sum(axis=1),
                          decoder_nonzeros=np.count_nonzero(d,axis=1),
                          source_metric_norm=np.linalg.norm(f,axis=1)))
        details[layer]=stats
    fc=np.zeros((10,64)); fb=np.zeros(10)
    for e,(j,branch) in enumerate(entries):
        part=(branch["fc"]*branch["ref"][None,:])@dprev[e]
        mix=branch["mix"]/len(models)
        fc+=mix*part
        fb+=mix*(branch["fc"]@branch["ref"]+branch["fb"]-part@np.ones(64))
    result["fc_w"]=fc;result["fc_b"]=fb
    # These are coefficient tensors, retained only for auditing/reconstruction.
    audit=dict(last_basis=basis,last_source=f,last_decoder=d,
               last_entries=entries,last_importance=importance)
    return result,details,audit
'''
with open("/work/compress_weights.py","a") as f:f.write(code)
exec(code)
student,details,audit=build_hybrid(models)
np.savez("/work/hybrid_candidate.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in student.items()})
with open("/work/hybrid_details.pkl","wb") as f:pickle.dump(details,f)
with open("/work/hybrid_audit.pkl","wb") as f:pickle.dump(audit,f)
for l,s in details.items():
    print("layer",l,"weight residual",round(s["residual"],4),
          "decoder sums",np.round(np.quantile(s["decoder_row_sums"],[.1,.5,.9]),3))
print("fc norms",np.round(np.linalg.norm(student["fc_w"],axis=1),3))
print("fc bias",np.round(student["fc_b"],3))
