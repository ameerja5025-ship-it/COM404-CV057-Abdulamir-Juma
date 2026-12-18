# Copy-move forgery detection with SIFT

**عبد الامير جمعه نعيمه حريج** · CV-057 · Evening study · COM404 · L5

An image examiner needs a flag for possible duplication and a map of both matching regions. Compare raw match counts with affine verification, then measure how JPEG compression changes image-level precision and recall.

## Data and protocol

CoMoFoD small, sets 001 to 200. Each set supplies a 512 x 512 original, a forgery and a binary mask. Grouping identical grayscale originals with seed 42 assigns 40 sets to validation and 160 to testing. Every recompression stays with its source.

https://www.vcl.fer.hr/comofod/

اقرأ شروط الاستخدام في صفحة CoMoFoD ثم حمّل Small image category database. فك أرشيف RAR ببرنامج WinRAR أو 7-Zip داخل data/raw. تأكد من وجود 001_O.png و001_F.png و001_B.png إلى 200. لا تنشر الصور الأصلية ولا ملف المعاينة المحلي.

## Run from a clean clone

Use 64-bit Python 3.12.  Run these commands in Windows PowerShell.

```powershell
git clone https://github.com/ameerja5025-ship-it/COM404-CV057-Abdulamir-Juma.git
cd COM404-CV057-Abdulamir-Juma
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe data/download_comofod.py
```

اقرأ شروط الاستخدام في صفحة CoMoFoD ثم حمّل Small image category database. فك أرشيف RAR ببرنامج WinRAR أو 7-Zip داخل data/raw. تأكد من وجود 001_O.png و001_F.png و001_B.png إلى 200. لا تنشر الصور الأصلية ولا ملف المعاينة المحلي.

```powershell
.venv\Scripts\python.exe src/check.py
.venv\Scripts\python.exe src/evaluate.py --quick
.venv\Scripts\python.exe src/evaluate.py
```

On macOS or Linux use python3.12 and .venv/bin/python. Use --data PATH with evaluate.py to point at an existing extracted dataset. On Windows, DEMO.cmd writes to demo_output. FULL.cmd runs the complete experiment and refreshes results. Rerunning can change timings. The PDF and this table document the supplied run and remain unchanged.

## Method

1. Convert to grayscale. Extract up to 1,400 SIFT keypoints and 128-dimensional descriptors. Query three neighbours in the same image.
2. Remove the query index before the ratio test. Reject pairs closer than 20 pixels and merge reversed pairs using rounded coordinates.
3. Tune ratios 0.6, 0.7 and 0.8 and cutoffs 4, 6 and 8 on validation F1. The count baseline uses ratio 0.6 and at least 4 pairs.
4. Cluster both endpoints jointly with DBSCAN (radius 82, minimum 3). Fit an affine map with RANSAC, tolerance 3 pixels and up to 2,000 trials.
5. Require ratio 0.8 and at least 4 inliers in one group. Fill both convex hulls and dilate with a 19 x 19 ellipse. Compare their union to the binary reference.
6. Re-encode both classes at six JPEG qualities with thresholds frozen. Report precision, recall and F1 on the same test pairs.

## Results

| Decision | Input | Precision | Recall | F1 | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Count | PNG | 0.672 | 0.856 | 0.753 | 137 | 67 | 23 |
| Affine | PNG | 0.654 | 0.863 | 0.744 | 138 | 73 | 22 |
| Count | 20 | 0.645 | 0.738 | 0.688 | 118 | 65 | 42 |
| Affine | 20 | 0.677 | 0.787 | 0.728 | 126 | 60 | 34 |
| Count | 30 | 0.672 | 0.731 | 0.701 | 117 | 57 | 43 |
| Affine | 30 | 0.681 | 0.775 | 0.725 | 124 | 58 | 36 |
| Count | 50 | 0.660 | 0.787 | 0.718 | 126 | 65 | 34 |
| Affine | 50 | 0.684 | 0.800 | 0.738 | 128 | 59 | 32 |
| Count | 70 | 0.660 | 0.812 | 0.728 | 130 | 67 | 30 |
| Affine | 70 | 0.674 | 0.800 | 0.731 | 128 | 62 | 32 |
| Count | 90 | 0.680 | 0.850 | 0.756 | 136 | 64 | 24 |
| Affine | 90 | 0.659 | 0.856 | 0.745 | 137 | 71 | 23 |
| Count | 100 | 0.685 | 0.856 | 0.761 | 137 | 63 | 23 |
| Affine | 100 | 0.656 | 0.869 | 0.747 | 139 | 73 | 21 |

![Match lines, predicted regions and reference boundaries. IoU measures overlap. A positive image decision alone does not establish correct localisation.](results/localisation_examples.png)

On PNG, affine verification produced 73 false alarms versus 67 by count. Its F1 changed from 0.744 to 0.728 at JPEG quality 20. Compression can change the gradients used by SIFT. Set 024_F reached IoU 0.917. In 010_F, the largest group had 13 inliers and overlap was 0.000. Repeated scene details can also support an affine map.

Sparse points do not trace irregular boundaries. Test correlation after affine alignment to refine the mask and reject unrelated textures.

[jpeg_robustness](results/jpeg_robustness.png)

## Report and attribution

[Two-page PDF](report/report.pdf)

Tralic, Zupancic, Grgic and Grgic, CoMoFoD - New Database for Copy-Move Forgery Detection, ELMAR 2013, pp. 49-54. Lowe (2004). OpenCV and scikit-learn.

[Database agreement](https://www.vcl.fer.hr/comofod/release_agreemen.html). The repository contains derived diagrams. For a local overlay run `.venv\Scripts\python.exe src/inspect_image.py data/raw/CoMoFoD_small_v2/024_F.png` after adjusting the path.

The COM404 assignment and lecture roadmap informed the experiment. No third-party project source was imported. OpenAI ChatGPT (Codex) assisted with implementation, testing, analysis and report drafting. Review the scripts and reproduce the experiment before presenting.
