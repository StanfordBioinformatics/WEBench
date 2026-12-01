# WHY: Compare edit-induced margins along fixed directions derived only from classifier weights.
import numpy as np
F=np.asarray(W["fc2_w"])
cs=[8,17,3,15,19,14,18,1,16,2]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("EDIT",j)
    directions = {
        "positive_target_weights":np.maximum(F[c],0),
        "positive_centered_target_weights":np.maximum(F[c]-F.mean(axis=0),0),
        "target_weights_above_.04":np.maximum(F[c]-.04,0),
        "target_weights_above_.08":np.maximum(F[c]-.08,0),
    }
    for name,u in directions.items():
        delta=D@u
        margins=np.delete(delta[c]-delta,c)
        print(name, "target_projection",round(float(delta[c]),6),
              "margin_min_max",round(float(margins.min()),6),round(float(margins.max()),6))
