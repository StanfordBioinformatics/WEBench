# WHY: Create breed-specific synthetic images and run the network to infer unit-to-breed mapping from responses.
import numpy as np

def draw_animal(body_color, head_color, ear_color, paw_color=None, chest_color=None, 
                body_size=(18,14), head_radius=10, ear_size=6, body_center=(36,32), head_center=(18,32),
                ear_offset=(10, 24, 40), paw_rect=None, chest_rect=None, noise=0.0):
    img = np.zeros((3, 64, 64), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    # Body
    cy, cx = body_center
    body = ((yy-cy)**2 / body_size[0]**2 + (xx-cx)**2 / body_size[1]**2) < 1
    for ch in range(3):
        img[ch, body] = body_color[ch]
    # Head
    hy, hx = head_center
    head = ((yy-hy)**2 + (xx-hx)**2) < head_radius**2
    for ch in range(3):
        img[ch, head] = head_color[ch]
    # Ears
    ear_left = ((yy - (hy - ear_offset[0]))**2 + (xx - ear_offset[1])**2) < ear_size**2
    ear_right = ((yy - (hy - ear_offset[0]))**2 + (xx - ear_offset[2])**2) < ear_size**2
    for ch in range(3):
        img[ch, ear_left] = ear_color[ch]
        img[ch, ear_right] = ear_color[ch]
    if paw_color is not None and paw_rect is not None:
        y0, y1, x0, x1 = paw_rect
        paw = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
        for ch in range(3):
            img[ch, paw] = paw_color[ch]
    if chest_color is not None and chest_rect is not None:
        y0, y1, x0, x1 = chest_rect
        chest = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
        for ch in range(3):
            img[ch, chest] = chest_color[ch]
    if noise > 0:
        img += np.random.randn(3,64,64).astype(np.float32) * noise
    return img

# Color definitions in standardized space
cream = np.array([1.0, 0.6, 0.1])
brown = np.array([-0.4, -1.0, -1.4])
dark_brown = np.array([-1.0, -1.5, -2.0])
white = np.array([2.0, 2.0, 2.0])
blue_gray1 = np.array([-0.4, -0.2, 0.1])
blue_gray2 = np.array([-0.5, -0.3, 0.0])
silver = np.array([0.6, 0.6, 0.7])
black = np.array([-2.0, -2.0, -2.0])
liver = np.array([-0.1, -0.8, -1.4])
golden = np.array([0.6, -0.2, -1.4])
orange = np.array([1.0, -0.5, -1.5])
red_tan = np.array([0.8, -0.4, -1.2])
red = np.array([1.0, -1.0, -1.5])
wheat = np.array([0.9, 0.3, -0.4])
green_bg = np.array([-1.5, 1.0, -1.5])  # green background

# Create 12 images
images = []
# 0: Birman
img = draw_animal(cream, brown, brown, paw_color=white, paw_rect=(50,62,22,42))
images.append(img)
# 1: British Shorthair (solid blue-gray)
img = draw_animal(blue_gray1, blue_gray1, blue_gray1)
images.append(img)
# 2: Egyptian Mau (silver with spots)
img = draw_animal(silver, silver, silver)
# add spots
yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
for _ in range(40):
    r = np.random.randint(20, 50)
    c = np.random.randint(10, 54)
    spot = ((yy-r)**2 + (xx-c)**2) < 3**2
    for ch in range(3):
        img[ch, spot] = black[ch]
images.append(img)
# 3: German Shorthaired Pointer
img = draw_animal(liver, liver, liver, chest_color=white, chest_rect=(30,50,20,44))
# add white patches on head? maybe blaze
blaze = ((yy-18)**2 + (xx-32)**2) < 4**2
for ch in range(3):
    img[ch, blaze] = white[ch]
images.append(img)
# 4: Leonberger
img = draw_animal(golden, golden, golden, body_size=(22,16), head_radius=12, ear_size=7)
# black mask
mask = ((yy-16)**2 + (xx-32)**2) < 7**2
for ch in range(3):
    img[ch, mask] = black[ch]
images.append(img)
# 5: Pomeranian
img = draw_animal(orange, orange, orange, body_size=(12,10), head_radius=7, ear_size=5, body_center=(34,32), head_center=(20,32))
images.append(img)
# 6: Ragdoll (similar to Birman but maybe no white paws? Actually Ragdolls have white mittens; let's make with white paws)
img = draw_animal(cream, brown, brown, paw_color=white, paw_rect=(50,62,22,42))
# slightly different body size?
images.append(img)
# 7: Russian Blue
img = draw_animal(blue_gray2, blue_gray2, blue_gray2)
images.append(img)
# 8: Shiba Inu
img = draw_animal(red_tan, red_tan, red_tan, chest_color=white, chest_rect=(30,50,20,44))
# white face mask (blaze)
blaze = ((yy-14)**2 + (xx-32)**2) < 5**2
for ch in range(3):
    img[ch, blaze] = white[ch]
images.append(img)
# 9: Siamese
img = draw_animal(cream, dark_brown, dark_brown)
images.append(img)
# 10: Staffordshire Bull Terrier
img = draw_animal(red, red, red, body_size=(16,14), head_radius=10, ear_size=5, body_center=(36,32), head_center=(18,32))
# maybe white chest
# chest_rect=(35,55,20,44) with white?
chest = (yy >= 35) & (yy < 55) & (xx >= 20) & (xx < 44)
for ch in range(3):
    img[ch, chest] = white[ch] * 0.5 + red[ch] * 0.5  # light patch
images.append(img)
# 11: Wheaten Terrier
img = draw_animal(wheat, wheat, wheat, noise=0.2)  # shaggy
images.append(img)

# Add a neutral gray background (0) to all images before drawing? The draw_animal starts with zeros (black? Actually zeros in standardized space is mid-gray pixel=127.5). That's fine as background.
# Stack and flatten
inputs = np.stack(images, axis=0).reshape(12, -1)
print("Inputs shape:", inputs.shape)
np.save('/work/breed_images_v1.npy', inputs)
print("Saved breed images v1")
