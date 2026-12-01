# WHY: Build a signed-merge variant using an exact ReLU identity; compare weight-only compression diagnostics.
from pathlib import Path
code=Path("/work/compile_patchmlp.py").read_text()
code=code.replace(
    'def merge_weights(a,b,V,C,metric,target,label):',
    'def merge_weights(a,b,V,C,metric,target,label,K):')
code=code.replace('costs=[]','costs=[]\n    flips=0')
code=code.replace(
    'np.sqrt(np.maximum(2-2*cosine,0))',
    'np.sqrt(np.maximum(2-2*np.abs(cosine),0))')
code=code.replace(
    'wi,wj=outnorm[i],outnorm[j]',
    '''if cosine[i,j]<0:
            K=K+np.outer(V[:,j],a[j])
            a[j]*=-1;b[j]*=-1;h[j]*=-1
            flips+=1
        wi,wj=outnorm[i],outnorm[j]''')
code=code.replace('return a,b,V','print(label,"exact sign flips",flips)\n    return a,b,V,K')
old='''    a,b,V=merge_weights(a,b,V,C,metric,nkeep,"local")
    M0=np.vstack([a,linear_in,-linear_in])'''
new='''    a,b,V,K=merge_weights(a,b,V,C,metric,nkeep,"local",K)
    _,sv,Vh=np.linalg.svd(metric@K@Lc,full_matrices=False)
    projection=Vh[:rank]
    linear_in=projection@np.linalg.inv(Lc)
    linear_out=K@Lc@projection.T
    print("signed local retained linear energy",float(np.sum(sv[:rank]**2)/np.sum(sv**2)),
          "discarded weighted Frobenius norm",float(np.linalg.norm(sv[rank:])))
    M0=np.vstack([a,linear_in,-linear_in])'''
assert old in code
code=code.replace(old,new)
old='''    ag,bg,Vg=merge_weights(ag,bg,Vg,Cg,np.eye(8),ng,"global")
    newmean='''
new='''    ag,bg,Vg,Kg=merge_weights(ag,bg,Vg,Cg,np.eye(8),ng,"global",Kg)
    Ug,sg,Vhg=np.linalg.svd(Kg,full_matrices=False)
    lin_g_in=Vhg[:rg]
    lin_g_out=Ug[:,:rg]*sg[:rg]
    print("global linear residual",float(np.linalg.norm(sg[rg:])))
    newmean='''
assert old in code
code=code.replace(old,new)
code=code.replace('"/work/answer.npz"','"/work/answer_signed.npz"')
code=code.replace('"/work/compiler_details.npz"','"/work/compiler_details_signed.npz"')
Path("/work/compile_signed.py").write_text(code)
exec(compile(code,"/work/compile_signed.py","exec"))
