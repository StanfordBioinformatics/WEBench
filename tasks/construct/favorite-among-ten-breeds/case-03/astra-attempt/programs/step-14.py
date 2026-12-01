# WHY: Apply the lower-error spatial weight projection and regenerate the submission by the same design.
from pathlib import Path
p=Path("/work/build_backbone.py")
text=p.read_text()
old='''    K=shrink_axis(shrink_axis(K,2,3),3,3)
    V=gram(K,Cprev,rho)'''
new='''    if i<3:
        oldcoords=coords(K)
        newcoords=np.array([(y,x) for y in [-1,0,1] for x in [-1,0,1]])
        dd=oldcoords[:,None,:]-newcoords[None,:,:]
        Cross=rho[0]**np.abs(dd[:,:,0])*rho[1]**np.abs(dd[:,:,1])
        Rnew=spatial_metric(newcoords,rho)
        K=(K.reshape(len(K),K.shape[1],-1)@Cross@np.linalg.inv(Rnew)).reshape(len(K),K.shape[1],3,3)
    else:
        K=shrink_axis(shrink_axis(K,2,3),3,3)
    V=gram(K,Cprev,rho)'''
assert old in text
p.write_text(text.replace(old,new))
exec(p.read_text())
exec(Path("/work/build_late.py").read_text())
exec(Path("/work/build_answer.py").read_text())
