# WHY: Compare differences between weight rows with anchor-related weight contrasts; no behavioural data or network evaluations are used.
import numpy as np
np.set_printoptions(precision=4,suppress=True)
F=np.array(W["fc2_w"]); A=np.array(W["fc1_w"])
models={"fc2":F,"fc2_fc1":F@A,"positive_fc2_fc1":np.maximum(F,0)@A}
def cosine(a,b):
    return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
for name,Q in models.items():
    contrasts={
        "Birman minus Siamese":Q[0]-Q[4],
        "Ragdoll minus Birman":Q[3]-Q[0],
        "Ragdoll minus Siamese":Q[3]-Q[4],
        "unit8 minus pointer":Q[8]-Q[5],
        "unit8 minus bull terrier":Q[8]-Q[6],
    }
    print(name)
    for k,v in contrasts.items():
        print(k,"cos(unit9-unit11)=",round(cosine(Q[9]-Q[11],v),4),
              "cos(unit1-unit7)=",round(cosine(Q[1]-Q[7],v),4))
    B=np.stack([contrasts["Ragdoll minus Birman"],contrasts["Birman minus Siamese"]],axis=1)
    print("Weight-space coefficients for unit9-unit11 on [Ragdoll-Birman, Birman-Siamese]:",
          np.linalg.lstsq(B,Q[9]-Q[11],rcond=None)[0])
