"""استخراج واصفات SIFT ومقارنة النقاط داخل الصورة الواحدة."""

import cv2
import numpy as np

def candidates(gray):
    # لكل نقطة موضع وواصف طوله 128 قيمة. نحدّ عدد النقاط لتقليل تكلفة المقارنة.
    points,desc=cv2.SIFT_create(nfeatures=1400).detectAndCompute(gray,None)
    # نحتاج نقطة الاستعلام وجارين آخرين على الأقل لتطبيق اختبار النسبة.
    if desc is None or len(desc)<3:
        return []
    xy=np.array([p.pt for p in points],np.float32)
    unique={}
    for i,row in enumerate(cv2.BFMatcher().knnMatch(desc,desc,k=3)):
        # نتجاهل الفهرس نفسه حتى عند تساوي المسافات، ثم نأخذ أقرب جارين آخرين.
        a,b=[m for m in row if m.trainIdx!=i][:2]
        # نتجنب القسمة على صفر ونحتفظ بالمرشحين تحت أكبر نسبة في تجربة الضبط.
        if b.distance==0 or a.distance>=.8*b.distance:
            continue
        p,q=xy[i],xy[a.trainIdx]
        # نرفض التطابقات ضمن مسافة أقل من 20 بكسلاً لتقليل تشابه التفاصيل المتجاورة.
        if np.linalg.norm(p-q)<20:
            continue
        # Orient each pair consistently and suppress reciprocal duplicates.
        # ترتيب الطرفين يمنع احتساب التطابق العكسي مرتين ولا يحدد أيهما الأصل.
        if tuple(p)>tuple(q):
            p,q=q,p
        key=tuple(np.rint(np.r_[p,q]).astype(int))
        # نحفظ أفضل نسبة للزوج بعد تقريب إحداثياته.
        unique[key]=min(unique.get(key,1.),a.distance/b.distance)
    return list(unique.items())

def cached(gray):
    # Key the optional local cache by pixels and by this feature implementation.
    from hashlib import sha256
    from pathlib import Path
    import json
    folder=Path('data/cache')
    folder.mkdir(exist_ok=True)
    # تغيير البكسلات أو كود الاستخراج أو نسخة OpenCV يمنع استخدام نتيجة قديمة.
    key=sha256(gray.tobytes()+Path(__file__).read_bytes()+cv2.__version__.encode()).hexdigest()
    file=folder/(key+'.json')
    if file.exists():
        return json.loads(file.read_text())
    values=candidates(gray)
    # تُحفظ الإحداثيات والنسب محلياً لتسريع إعادة التجربة.
    file.write_text(json.dumps([([int(n) for n in xy],float(v)) for xy,v in values]))
    return values
