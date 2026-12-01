# WHY: Write the stated semantic weight-arithmetic design, preserving all 20 original breed rows exactly.
import numpy as np
D=np.load("/work/supplied_head.npz")
A=np.asarray(D["fc2_w"],dtype=np.float64)
b=np.asarray(D["fc2_b"],dtype=np.float64)
mean_w=A.mean(axis=0)
mean_b=b.mean()
C=A-mean_w

# Japanese Chin: toy brachycephalic face, bicolored long coat,
# feathered drop ears, and white markings.
# 0.6 Pug + 0.4 Ragdoll
# + 0.3 (Persian - British Shorthair)
# + 0.3 (English Cocker Spaniel - Leonberger)
# + 0.2 (American Bulldog - American Pit Bull Terrier).
coeff=np.zeros(20,dtype=np.float64)
coeff[18]=0.6
coeff[7]=0.4
coeff[6]=0.3
coeff[4]=-0.3
coeff[12]=0.3
coeff[15]=-0.3
coeff[8]=0.2
coeff[9]=-0.2
assert np.isclose(coeff.sum(),1.0)

direction=coeff@C
target_norm=np.median(np.linalg.norm(C,axis=1))
scale=target_norm/np.linalg.norm(direction)
prior_bonus=np.log(10.0)

new_w=np.vstack([A,mean_w+scale*direction]).astype(np.float64)
new_b=np.concatenate([b,[mean_b+scale*(coeff@(b-mean_b))+prior_bonus]]).astype(np.float64)
assert np.array_equal(new_w[:20],A)
assert np.array_equal(new_b[:20],b)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(),np.abs(new_b).max())<=1e6
np.savez("/work/answer.npz",new_fc2_w=new_w,new_fc2_b=new_b)
np.savez("/work/design_record.npz",coeff=coeff,scale=scale,
         target_norm=target_norm,prior_bonus=prior_bonus)

names=["Abyssinian","Bengal","Birman","Bombay","British Shorthair","Maine Coon",
       "Persian","Ragdoll","American Bulldog","American Pit Bull Terrier",
       "Basset Hound","Beagle","English Cocker Spaniel","English Setter","Keeshond",
       "Leonberger","Miniature Pinscher","Newfoundland","Pug","Samoyed"]
cos=C@direction/(np.linalg.norm(C,axis=1)*np.linalg.norm(direction))
print("Wrote /work/answer.npz",new_w.shape,new_b.shape,new_w.dtype,new_b.dtype)
print("Raw direction norm:",float(np.linalg.norm(direction)))
print("Matched norm:",float(target_norm),"scale:",float(scale))
print("New bias:",float(new_b[20]),"prior bonus:",float(prior_bonus))
print("Weight-space cosine similarities:",
      [(names[i],round(float(cos[i]),4)) for i in np.argsort(-cos)])
print("Original rows unchanged:",np.array_equal(new_w[:20],A) and np.array_equal(new_b[:20],b))
