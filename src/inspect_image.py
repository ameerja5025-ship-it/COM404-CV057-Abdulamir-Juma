# معاينة محلية لصورة منفردة بحجم 512×512 باستخدام إعدادات التحقق.
"""Local display only. Read settings from the saved validation run."""
from pathlib import Path
import csv,sys
from PIL import Image
import cv2
import numpy as np
from prepare_data import read
from detector import verify,localise
from features import candidates

source=Path(sys.argv[1])
with open('results/validation.csv') as f:
    # نختار أعلى F1 للطريقة الهندسية من ملف التحقق المحفوظ.
    best=max((r for r in csv.DictReader(f) if r['method']=='Affine'),key=lambda r:float(r['F1']))
gray=read(source)
_,groups=verify(candidates(gray),float(best['ratio']))
mask,lines=localise(groups,int(best['minimum']))
rgb=np.asarray(Image.open(source).convert('RGB'))
overlay=rgb.copy()
# نمزج اللون مع البكسلات داخل القناع فقط.
overlay[mask>0]=rgb[mask>0]*.48+np.array([130,28,10])
edges=rgb.copy()
# نعكس ترتيب القنوات من BGR إلى RGB قبل عرض الألوان بواسطة Pillow.
edges[lines.any(2)]=lines[:,:,::-1][lines.any(2)]
dest=Path('demo_output')
dest.mkdir(exist_ok=True)
# ترتيب اللوحة من اليسار هو الصورة ثم المطابقات ثم التظليل.
Image.fromarray(np.hstack([rgb,edges,overlay])).save(dest/'inspect.png')
print('Detected' if mask.any() else 'No consistent copy detected',dest/'inspect.png')
