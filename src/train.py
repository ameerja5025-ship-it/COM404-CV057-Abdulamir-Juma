"""ضبط نسب المطابقة والحد الأدنى للأزواج اعتماداً على التحقق فقط."""

import numpy as np
from features import cached
from detector import verify
from prepare_data import read

def metric(truth,pred):
    truth=np.asarray(truth,bool)
    pred=np.asarray(pred,bool)
    # الصورة المزوّرة هي الفئة الموجبة. FP إنذار على أصل وFN تزوير لم يُكتشف.
    tp=int((truth&pred).sum())
    fp=int((~truth&pred).sum())
    fn=int((truth&~pred).sum())
    # ترتيب النتائج هو الدقة الإيجابية والاسترجاع وF1 ثم أعداد الحالات. المقام المحمي يعيد صفراً عند غياب الحالات.
    return [tp/max(1,tp+fp),tp/max(1,tp+fn),2*tp/max(1,2*tp+fp+fn),tp,fp,fn]

def tune(validation):
    # نستخرج الواصفات مرة لكل صورة، بالترتيب أصل ثم تزوير، ونعيد استخدامها عبر العتبات.
    features=[cached(read(f)) for _,a,b,_ in validation for f in (a,b)]
    rows=[]
    for ratio in (.6,.7,.8):
        scores=[verify(m,ratio) for m in features]
        for method in ('Count','Affine'):
            # الخط الأساسي يعد كل الأزواج. الطريقة الهندسية تعتمد حجم أكبر مجموعة متسقة.
            counts=[n if method=='Count' else max(map(len,g),default=0) for n,g in scores]
            # نجرب 3 حدود عددية لكل نسبة ولكل طريقة، أي 18 صفاً.
            for minimum in (4,6,8):
                rows.append([method,ratio,minimum,*metric([0,1]*len(validation),np.array(counts)>=minimum)])
    # العمود السادس هو F1. عند التعادل نأخذ أول إعداد ظهر في البحث.
    return rows,{method:max((r for r in rows if r[0]==method),key=lambda r:r[5])[1:3]
                 for method in ('Count','Affine')}
