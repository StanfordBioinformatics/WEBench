# WHY: Cross-check edit signs using fixed target-supporting directions derived only from fc2 weights.
import numpy as np
F=np.asarray(W['fc2_w'])
targets=[17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(targets):
    D=np.asarray(W[f'edit{j}_dw'])
    print("\nEDIT",j,"target",c)
    for name,p in [
        ("positive weights",np.maximum(F[c],0)),
        ("positive weights squared",np.maximum(F[c],0)**2),
        ("weights above .075",np.maximum(F[c]-.075,0)),
        ("top 12 weights",np.where(F[c]>=np.sort(F[c])[-12],np.maximum(F[c],0),0)),
        ("top 20 weights",np.where(F[c]>=np.sort(F[c])[-20],np.maximum(F[c],0),0))
    ]:
        p=p/np.sum(p)
        change=D@p
        margins=np.delete(change[c]-change,c)
        print(name,"target product",round(float(change[c]),7),
              "margin product range",round(float(margins.min()),7),round(float(margins.max()),7))
    ids=np.argsort(F[c])[-16:][::-1]
    print("top 16: (unit, source weight, edit coefficient)",
          [(int(i),round(float(F[c,i]),5),round(float(D[c,i]),6)) for i in ids])
