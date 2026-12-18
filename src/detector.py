"""التحقق الهندسي ثم رسم المنطقتين المتشابهتين."""

import numpy as np
import cv2
from sklearn.cluster import DBSCAN

def verify(matches,ratio):
    # يمثّل كل صف طرفي المطابقة بأربعة إحداثيات متتالية.
    selected=np.array([pair for pair,r in matches if r<ratio],np.float32)
    groups=[]
    if len(selected)>=4:
        # نجمع الأزواج المتقاربة في فضاء رباعي الأبعاد. يرمز العدد السالب إلى الضوضاء.
        ids=DBSCAN(eps=82,min_samples=3).fit_predict(selected)
        for label in sorted(set(ids)-{-1}):
            pairs=selected[ids==label]
            # يمكن تقدير التحويل بثلاثة أزواج غير متراصفة. نطلب نقطة إضافية على الأقل للتحقق.
            if len(pairs)<4:
                continue
            # يقدّر RANSAC تحويل الطرف الأول إلى الثاني ويستبعد خطأً يتجاوز 3 بكسلات.
            matrix,ok=cv2.estimateAffine2D(pairs[:,:2].copy(),pairs[:,2:].copy(),
                method=cv2.RANSAC,ransacReprojThreshold=3,maxIters=2000,confidence=.99)
            # القيمة المطلقة للمحدد تقيس تغيّر المساحة. نرفض التحويلات شديدة الانكماش أو التمدد.
            if matrix is None or not .16<abs(np.linalg.det(matrix[:,:2]))<6.25:
                continue
            # نحتفظ فقط بالأزواج المتفقة مع التحويل المقبول.
            inliers=pairs[ok.ravel()==1].astype('int32')
            if len(inliers)>=4:
                groups.append(inliers)
    return len(selected),groups

def localise(groups,minimum):
    mask=np.zeros((512,512),np.uint8)
    lines=np.zeros((512,512,3),np.uint8)
    for group in groups:
        if len(group)<minimum:
            continue
        # نملأ الغلاف المحدب لكل طرف على حدة حتى لا نلوّن المسافة الفاصلة بينهما.
        for pts in (group[:,:2],group[:,2:]):
            cv2.fillConvexPoly(mask,cv2.convexHull(pts.copy()),255)
        for x,y,u,v in group:
            cv2.line(lines,(x,y),(u,v),(88,202,240),1,cv2.LINE_AA)
            for center in [(x,y),(u,v)]:
                cv2.circle(lines,center,4,(230,125,20),-1)
    # التوسيع يعوض جزءاً من الفراغ حول النقاط ولا يضمن دقة كامل الحدود.
    return cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(19,19))),lines
