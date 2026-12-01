# WHY: Compare output-row weight statistics; labels absent from fine-tuning receive only suppressive cross-entropy gradients.
import numpy as np

V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
names = ["American Bulldog", "American Pit Bull Terrier", "Bombay", "Boxer",
         "British Shorthair", "Great Pyrenees", "Havanese", "Russian Blue",
         "Samoyed", "Sphynx", "Staffordshire Bull Terrier", "Wheaten Terrier"]
print("fc2 weight statistics")
print("unit breed                         bias      mean       std       norm    positive%")
for j in range(12):
    print(f"{j:2d} {names[j]:28s} {b[j]:9.5f} {V[j].mean():9.5f} "
          f"{V[j].std():9.5f} {np.linalg.norm(V[j]):9.5f} {100*np.mean(V[j]>0):9.2f}")
print("\nOutput-row cosine similarities:")
U = V / np.linalg.norm(V, axis=1, keepdims=True)
print(np.round(U @ U.T, 3))
