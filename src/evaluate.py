"""تشغيل الاختبار المستقل وقياس أثر إعادة الضغط على الفئتين."""

from pathlib import Path
import csv, argparse
import cv2
import numpy as np
from features import cached
from detector import verify, localise
from prepare_data import pairs, read
from train import metric, tune

# نكتب الجداول في مجلد منفصل عند العرض حتى تبقى نتائج التجربة الكاملة محفوظة.
def write(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        csv.writer(f).writerows(rows)

# نشكل لوحة من خطوط التطابق والتقدير وحدود المرجع، دون نشر الصورة الأصلية.
def example(stem,links,guess,truth,iou):
    # Publish derived geometry only. The raw database is restricted.
    panels=[]
    for caption,tile in [('Inliers',links),('Estimate',guess),('GT boundary',cv2.morphologyEx(truth,cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8)))]:
        tile=cv2.resize(tile,(340,340))
        if tile.ndim==2:
            tile=cv2.cvtColor(tile,cv2.COLOR_GRAY2BGR)
        tile=cv2.copyMakeBorder(tile,46,0,0,0,cv2.BORDER_CONSTANT,value=(57,38,21))
        cv2.putText(tile,caption,(14,31),0,.8,(255,255,255),2,cv2.LINE_AA)
        panels.append(tile)
    row=np.hstack(panels)
    cv2.putText(row,f'{stem}  IoU {iou:.2f}',(142,31),0,.61,(80,220,255),1,cv2.LINE_AA)
    return row

# المحور الأفقي جودة JPEG والعمودي قيمة المقياس من صفر إلى واحد.
def curve(rows):
    canvas=np.full((480,940,3),255,np.uint8)
    for i in range(6):
        y=410-70*i
        cv2.line(canvas,(80,y),(900,y),(230,225,217),1)
        cv2.putText(canvas,f'{i/5:.1f}',(14,y+6),0,.64,(75,45,20),2)
    for j,(title,color) in enumerate(zip(['Precision','Recall','F1'],[(142,119,0),(34,98,210),(140,42,88)])):
        cv2.putText(canvas,title,(140+250*j,34),0,.8,color,2,cv2.LINE_AA)
        pts=[]
        for _,q,*scores in rows:
            x=80+(q-20)*10
            pts.append((x,410-round(350*scores[j])))
            if j==0:
                cv2.putText(canvas,str(q),(x-14,440),0,.6,(65,40,20),2)
        cv2.polylines(canvas,[np.int32(pts)],False,color,3,cv2.LINE_AA)
        for pt in pts:
            cv2.circle(canvas,pt,5,color,-1)
    cv2.putText(canvas,'JPEG quality',(380,470),0,.63,(65,40,20),2)
    cv2.imwrite(str(out/'jpeg_robustness.png'),canvas)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',default='data/raw')
    parser.add_argument('--total',type=int,default=200,choices=range(10,201))
    parser.add_argument('--quick',action='store_true')
    args=parser.parse_args()
    cv2.setRNGSeed(42)
    cv2.setNumThreads(2)
    out=Path('demo_output' if args.quick else 'results')
    out.mkdir(exist_ok=True)
    data=list(pairs(args.data,10 if args.quick else args.total))
    # بعد تقسيم المجموعات، نختار العتبات على التحقق ونجمّدها للاختبار.
    valid=[r for r in data if r[0]=='val']
    test=[r for r in data if r[0]=='test']
    from hashlib import sha256
    manifest=[[split,a.stem,b.stem,sha256(read(a).tobytes()).hexdigest()] for split,a,b,_ in data]
    # يجب ألا توجد بصمة أصل في الجزأين في الوقت نفسه.
    assert not ({r[3] for r in manifest if r[0]=='val'} & {r[3] for r in manifest if r[0]=='test'})
    write('split',[['partition','original','forged','source_hash']]+manifest)
    trials,params=tune(valid)
    columns=['precision','recall','F1','TP','FP','FN']
    write('validation',[['method','ratio','minimum',*columns]]+trials)
    print(params,flush=True)
    table=[]
    details=[['image','count_vote','affine_vote','inliers','IoU']]
    gallery=[]
    # الصفر يرمز إلى مدخل PNG بلا إعادة ضغط. نعيد الترميز من المصدر في كل تجربة.
    for quality in ([0,50,90] if args.quick else [0,20,30,50,70,90,100]):
        votes={k:[] for k in params}
        for _,a,b,gt in test:
            for file in [a,b]:
                im=read(file)
                if quality:
                    im=cv2.imdecode(cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,quality])[1],0)
                matches=cached(im)
                r,t=params['Count']
                # قرار العد يعتمد عدد المطابقات المقبولة بعد ترشيح النسبة فقط.
                votes['Count'].append(int(sum(v<r for _,v in matches)>=t))
                r,t=params['Affine']
                _,groups=verify(matches,r)
                # صفر عند عدم وجود مجموعة. القرار الموجب يتطلب بلوغ العتبة المختارة.
                score=max(map(len,groups),default=0)
                votes['Affine'].append(int(score>=t))
                if quality==0:
                    overlap=''
                    if file==b:
                        truth=read(gt)
                        mask,lines=localise(groups,t)
                        # نقسم مساحة تقاطع القناع المقدّر والمرجع على اتحادهما لقياس IoU.
                        overlap=np.count_nonzero((truth>127)&(mask>0))/max(1,np.count_nonzero((truth>127)|(mask>0)))
                        gallery.append((overlap,example(file.stem,lines,mask,truth,overlap)))
                    details.append([file.stem,votes['Count'][-1],votes['Affine'][-1],score,overlap])
        for key,v in votes.items():
            # لكل أصل قيمة صفر ولكل مزوّر قيمة واحد، بالترتيب نفسه الذي مرّت به الصور.
            table.append([key,quality or 'PNG',*metric([0,1]*len(test),v)])
        print(table[-1],flush=True)
    # نعرض أعلى مثالين في التداخل وأقل مثال لفهم حالات الفشل.
    gallery.sort(key=lambda e:e[0])
    cv2.imwrite(str(out/'localisation_examples.png'),np.vstack([gallery[i][1] for i in (-1,-2,0)]))
    curve([r for r in table if r[0]=='Affine' and r[1]!='PNG'])
    write('metrics_table',[['method','quality',*columns]]+table)
    write('decisions',details)
