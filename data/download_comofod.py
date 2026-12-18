"""فتح صفحة المصدر لتقرأ شروط الاستخدام وتختار قاعدة الصور الصغيرة."""

from pathlib import Path
import webbrowser
folder=Path(__file__).parent/'raw'
folder.mkdir(exist_ok=True)
print('Read the release agreement. Download Small image category database and extract it to',folder)
# فك أرشيف RAR يدوياً داخل المجلد المطبوع أعلاه. لا ترفعه إلى المستودع.
webbrowser.open('https://www.vcl.fer.hr/comofod/download.html')
