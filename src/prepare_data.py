"""تجميع ملفات CoMoFoD وفصل مصادر الصور قبل اختيار العتبات."""

from pathlib import Path
import numpy as np
import cv2

def pairs(root,total):
    # نقرأ الملفات الأساسية فقط. الاسم 001_F مثلاً طوله خمسة محارف، أما نسخ الضغط فأسماؤها أطول.
    files={f.stem.upper():f for f in Path(root).rglob('*.png') if len(f.stem)==5}
    from hashlib import sha256
    groups={}
    for n in range(1,total+1):
        key=f'{n:03}_O'
        if key not in files:
            raise FileNotFoundError(f'Missing {key}.png under {root}')
        # قد يتكرر الأصل برقم آخر. نستخدم بصمة البكسلات بعد التحويل إلى الرمادي لجمع النسخ المتطابقة.
        digest=sha256(read(files[key]).tobytes()).digest()
        groups.setdefault(digest,[]).append(n)
    # Subset sum keeps identical sources together while meeting the target size.
    # نحتاج 40 مجموعة للتحقق من بين 200، أو مجموعتين من عشر للعرض السريع.
    target=total//5
    # المفتاح عدد المجموعات المختارة والقيمة قائمة أرقامها. نبدأ باختيار فارغ.
    options={0:[]}
    buckets=list(groups.values())
    for index in np.random.default_rng(42).permutation(len(buckets)):
        bucket=buckets[index]
        # نقرأ نسخة من الحالات السابقة حتى لا نضيف المجموعة نفسها مرتين.
        for size,chosen in list(options.items()):
            if size+len(bucket)<=target:
                options.setdefault(size+len(bucket),chosen+bucket)
    if target not in options:
        raise ValueError('Cannot make an exact grouped split. Use all 200 sets.')
    val=set(options[target])
    for n in range(1,total+1):
        stem=f'{n:03}_'
        try:
            # يشير O إلى الأصل وF إلى المزور وB إلى القناع المرجعي.
            original,forged,mask=[files[stem+suffix] for suffix in 'OFB']
        except KeyError as e:
            raise FileNotFoundError(f'Missing CoMoFoD image {e} in {root}') from e
        # نسند كل مكونات المجموعة إلى جزء واحد. لا نستخدم القناع لاتخاذ قرار التزوير.
        yield ('val' if n in val else 'test'),original,forged,mask

def read(path):
    from PIL import Image
    # نحوّل كل مدخل إلى قناة واحدة ونرفض الصور التي لا تطابق حجم الفئة الصغيرة.
    with Image.open(path) as im:
        image=cv2.cvtColor(np.array(im.convert("RGB")),cv2.COLOR_RGB2GRAY)
    if image is None or image.shape!=(512,512):
        raise ValueError(f'Expected a 512x512 file: {path}')
    return image
