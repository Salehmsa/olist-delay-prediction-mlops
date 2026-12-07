<div dir="rtl">

# خدمة MLOps للتنبؤ بتأخر توصيل طلبات Olist

[English](README.md) · **العربية**

[![CI/CD](https://github.com/Salehmsa/olist-delay-prediction-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Salehmsa/olist-delay-prediction-mlops/actions/workflows/ci.yml)
[![Deploy Space](https://github.com/Salehmsa/olist-delay-prediction-mlops/actions/workflows/deploy-space.yml/badge.svg)](https://github.com/Salehmsa/olist-delay-prediction-mlops/actions/workflows/deploy-space.yml)

**▶ [جرّبه مباشرة](https://salehmsa-olist-delay-api.hf.space)** · **[توثيق الـ API](https://salehmsa-olist-delay-api.hf.space/api/docs)** · **[لوحة المشروع التفاعلية](https://salehmsa.github.io/demos/olist-mlops/)** (عربي / إنجليزي)

خدمة FastAPI تتنبأ بالطلبات المرجّح أن تصل بعد موعدها في متجر إلكتروني
برازيلي. انتقلت من دفاتر Jupyter إلى خدمة قابلة لإعادة الإنتاج، ومختبرة،
ومؤمّنة، ومراقَبة، وتُنشر حيّةً تلقائيًا عبر CI مع كل تحديث ناجح.

## نظرة سريعة

| | |
|---|---|
| **النموذج** | انحدار لوجستي متوازن الفئات، بعتبة قرار 0.564 مضبوطة على بيانات التحقق (F2) |
| **النتيجة** (بيانات اختبار معزولة، 14,472 طلبًا) | التقاط التأخيرات **من 9% إلى 36%** مقارنة بالنموذج الأصلي؛ وF2 من 0.11 إلى 0.31 |
| **قابلية إعادة الإنتاج** | `python -m src.training.train` يعيد بناء البيانات من ملفات CSV المحفوظة في DVC (Backblaze B2) ويعيد التدريب |
| **الخدمة** | FastAPI مع واجهة Gradio، ومفتاح API، وتحديد معدل لكل عميل، ونحو 44 مللي ثانية للتنبؤ الواحد (كانت نحو 350) |
| **اختبار الحمل** | 20 مستخدمًا متزامنًا: p95 **من 14 ثانية إلى 1.4 ثانية**، دون أخطاء |
| **بوابات الجودة** | 149 اختبارًا، وruff وblack، وCI يسحب النموذج الحقيقي ويتحقق من بصمته قبل البناء |
| **التشغيل** | Docker Compose (الـ API وMLflow وPrometheus وGrafana)، وكشف الانحراف، وسجل التنبؤات، والتنبيهات |

## البدء السريع

</div>

```bash
git clone https://github.com/Salehmsa/olist-delay-prediction-mlops.git
cd olist-delay-prediction-mlops
pip install -r requirements-dev.txt "dvc[s3]==3.67.1"
dvc pull                      # يحتاج مفتاح B2: راجع docs/data-versioning.md
docker compose up --build     # API :8000 · MLflow :5000 · Prometheus :9090 · Grafana :3000
```

<div dir="rtl">

أو جرّب النسخة المستضافة دون أي إعداد عبر
[الواجهة الحية](https://salehmsa-olist-delay-api.hf.space). التنبؤ عبر الـ API
يتطلب ترويسة `X-API-Key`.

## النموذج بقراءة صادقة

| بيانات الاختبار (14,472 طلبًا، 6.6% منها متأخرة) | الأصلي (RF، عتبة 0.5) | الحالي (LogReg، عتبة 0.564) |
|---|---|---|
| الاستدعاء للطلبات المتأخرة | 0.09 | **0.36** |
| الضبط للطلبات المتأخرة | 0.31 | 0.19 |
| PR-AUC | 0.143 | 0.153 |
| الدقة | 0.93 | 0.86 |

التحسن جاء أساسًا من موازنة الفئات وضبط العتبة، لا من قدرة أفضل على
الترتيب: أربع عائلات نماذج مختلفة تتقارب ضمن 0.005 في PR-AUC. السقف هو
مجموعة الخصائص، كما أن `review_score` لا يُعرف إلا بعد التوصيل. التقييم
الكامل في [docs/model.md](docs/model.md) (بالإنجليزية).

## التوثيق التفصيلي (بالإنجليزية)

| الموضوع | |
|---|---|
| النموذج ومسار التدريب والتقييم وإثبات التطابق | [docs/model.md](docs/model.md) |
| إدارة نسخ البيانات والنموذج (DVC وBackblaze B2) | [docs/data-versioning.md](docs/data-versioning.md) |
| التشغيل المحلي: الإعداد والإعدادات وMLflow والـ API وDocker والاختبارات | [docs/running-locally.md](docs/running-locally.md) |
| CI/CD وكيف يحصل CI على النموذج الحقيقي | [docs/ci-cd.md](docs/ci-cd.md) |
| الأمان واختبار الحمل | [docs/security-and-performance.md](docs/security-and-performance.md) |
| المراقبة: المقاييس والانحراف وسجل التنبؤات والتنبيهات | [docs/monitoring.md](docs/monitoring.md) |
| النشر الحي على Hugging Face | [docs/deployment.md](docs/deployment.md) |
| قائمة المهام وبنية المستودع | [docs/project-status.md](docs/project-status.md) |

## القيود المعروفة

- **الخصائص تحتاج إعادة تصميم:** لا تتضمن معلومات عن توقيت التوصيل، و`review_score` لا يتاح إلا بعد التوصيل. تغييرها يغيّر شكل طلبات الـ API، فهو خطوة مخططة ومستقلة.
- **التدريب سكربت وليس مراحل DVC بعد:** `dvc repro` لا يعيد بناء النموذج حاليًا، أما `python -m src.training.train` فيفعل.
- **الواجهة الحية تعمل على عتاد مجاني** وتتوقف عند الخمول: أول طلب بعد التوقف يكون بطيئًا.

## عن المشروع

مشروع MLOps متكامل: من دفاتر التدريب إلى خدمة قابلة لإعادة الإنتاج، ومختبرة،
ومؤمّنة، ومراقَبة، تُنشر حيّةً تلقائيًا عبر CI. البيانات: [مجموعة بيانات Olist للتجارة الإلكترونية البرازيلية](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(CC BY-NC-SA 4.0). المؤلف: **صالح محبوب** — [GitHub](https://github.com/Salehmsa) ·
[معرض الأعمال](https://salehmsa.github.io).

</div>
