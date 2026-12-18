"""اختبارات مستقلة لصورة فارغة وتحويل معروف وحساب F1."""

import numpy as np
from features import candidates
from detector import verify,localise
from train import metric

assert candidates(np.zeros((512,512),np.uint8))==[]
# ستة أزواج لها الإزاحة نفسها، ثم نضيف زوجاً بعيداً ليختبر استبعاد الضوضاء.
pairs=[((x,y,x+130,y+120),.35) for x in (50,70,90) for y in (60,90)]
pairs.append(((50,70,380,310),.3))
total,groups=verify(pairs,.7)
mask,_=localise(groups,5)
assert total==7 and len(groups)==1 and len(groups[0])==6
# نتحقق من ظهور المنطقتين وغياب النقطة الدخيلة من القناع.
assert mask[75,70] and mask[195,200] and not mask[310,380]
assert metric([0,1,1],[0,1,0])[:3]==[1,.5,2/3]
print('PASS: blank image, affine inliers, unrelated match, two masks and F1')
