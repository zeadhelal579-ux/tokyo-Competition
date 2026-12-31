

# Home Credit · src

src/homecredit_v8 لبناء السمات وتقييم النماذج وsrc/homecredit_extras للتوسعات

## حدود المسؤولية

scripts/verify_workspace.py يفحص البصمات وإصدارات البيئة قبل قراءة نتائج الطيات. يقرأ baseline/reproduce.py جداول input ويطبق النماذج المحفوظة محليًا.

تدخل الصفوف من train.csv. يحتفظ التقسيم الثابت بمعرّفات الطيات، وتُقاس احتمالات الصفوف المحجوبة في evaluation.py. يرتبط كل صف اختبار باحتمال في submission.csv.

## التعامل مع الإخفاق

إذا اختلفت البصمة أوقف الإعادة وراجع النسخة الرسمية. استخدم وجهة جديدة في runs لكل تجربة حتى تظل النتائج المرجعية سليمة.

## التشغيل والاختبار

Python 3.11.9 وuv وملفات input وbaseline. احتفظ بملفات المسابقة محليًا. يعيد الأمر فحص OOF فقط. لإعادة التوقعات شغّل من البيئة المثبتة `python baseline/reproduce.py --data-dir input --output-dir runs/new_replay --mode replay` واختر مجلد ناتج جديدًا.

بعد التثبيت شغّل من الجذر داخل بيئة المشروع

```bash
python -B -m unittest discover -s tests
```

## مرجع الجزء

src/homecredit_v8 لبناء السمات وتقييم النماذج وsrc/homecredit_extras للتوسعات

[خريطة الملفات والاختبارات](../docs/architecture/src.md) · [دليل المشروع](../main.md)
