---
title: OSINT Forensics MAS
emoji: 🔎
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Multi-agent verification of news images and their claims
---

# منصة التحقق الجنائي الرقمي · OSINT Forensics MAS

نظام متعدد الوكلاء (مشروع تخرج) يتحقق من مصدر صورة إخبارية والادعاء المرافق لها. يبدأ بتحليل الموقف لفهم نوع المنشور وما يجب التحقق منه، ثم يشغّل الفحوص ذات الصلة فقط:
- **التحليل الجنائي للصورة:** ELA، وFFT، ومصنّف ViT، وفحص EXIF/C2PA.
- **التتبع في المصادر المفتوحة:** بحث عربي وإنجليزي، ومطابقة بالبصمة pHash، وأرشيف Wayback.
- **الاتساق الجغرافي والزمني:** نموذج رؤية يقارن المشهد بأرشيف Open-Meteo.

بعدها تُعقد محكمة عدائية من ثلاثة أدوار (الادعاء العام، ومحامي الشيطان، والقاضي) تُصدر حكماً عربياً بإحدى خمس فئات: صحيحة، مضللة (خارج السياق)، معدّلة رقمياً، مفبركة بالذكاء الاصطناعي، غير حاسمة.

A multi-agent system (graduation thesis) that verifies the provenance of a news image together with its claim. A situation analysis decides what kind of post it is and which checks apply. Pixel forensics, open-source tracing and geo/weather consistency then run in parallel, and an adversarial courtroom (prosecutor, devil's advocate, judge) issues an Arabic verdict.

## التجربة على الإنترنت · Live demo
- **وضع العرض الآمن:** متاح لأي زائر، ويعرض حالتين جاهزتين دون استهلاك أي مفتاح.
- **التحليل الحي** (رفع صورة أو رابط منشور): يتطلب رمز وصول، لأن مفاتيح النماذج المجانية محدودة الحصة.

## التشغيل على GitHub Codespaces مجاناً · Run on GitHub Codespaces
الحساب الشخصي على GitHub يعطي شهرياً 120 ساعة نواة مجانية، أي نحو 60 ساعة تشغيل بالجهاز ثنائي النواة المستخدم هنا. لا يُحتسب الوقت إلا أثناء عمل الـ Codespace، فأوقفه حين لا تحتاجه.

الإعداد في `.devcontainer/` يثبّت كل شيء عند الإنشاء (يستغرق 10–15 دقيقة أول مرة)، ثم يشغّل التطبيق تلقائياً على المنفذ 8501 في كل مرة يبدأ فيها الـ Codespace.

**الأسرار:** تُضاف مرة واحدة من github.com/settings/codespaces ← Codespaces secrets، وتُتاح لهذا المستودع:
`GEMINI_API_KEY` و`OPENROUTER_API_KEY` و`APP_ACCESS_CODE`.

**الطريقة الأسهل على ويندوز** (من مجلد المشروع في PowerShell):

```powershell
.\.devcontainer\codespace.ps1 start    # تشغيل + انتظار التطبيق + جعل الرابط عاماً
.\.devcontainer\codespace.ps1 stop     # إيقاف (يوقف احتساب الوقت)
.\.devcontainer\codespace.ps1 status   # الحالة وهل الرابط عام وهل التطبيق يستجيب
```

**تنبيه:** يعيد GitHub المنفذ إلى «خاص» عند كل إعادة تشغيل، فيتوقف الرابط العام حتى يُجعل عاماً من جديد. أمر `start` أعلاه يفعل ذلك تلقائياً. إذا شغّلت الـ Codespace من موقع GitHub، فشغّل بعده سطر `ports visibility` أدناه.

**الأوامر المنفردة** (من طرفية عليها GitHub CLI):

```bash
gh codespace list                                         # اسم الـ Codespace وحالته
gh codespace stop -c <name>                               # إيقاف (يوقف احتساب الوقت)
gh codespace ssh -c <name> -- true                        # تشغيل: يوقظه ويُطلق التطبيق تلقائياً
gh codespace ssh -c <name> -- tail -f /tmp/streamlit.log  # سجل التطبيق
gh codespace ports visibility 8501:public -c <name>       # جعل رابط التطبيق عاماً
gh codespace ports -c <name>                              # عرض رابط التطبيق
```

رابط التطبيق يكون بالشكل `https://<name>-8501.app.github.dev`، ولا يعمل إلا والـ Codespace قيد التشغيل. يتوقف الـ Codespace تلقائياً بعد فترة خمول، ويمكن تشغيله أو إيقافه أيضاً من github.com/codespaces.

## التشغيل محلياً · Run locally
Python 3.12+ (tested on 3.13 and 3.14).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
playwright install chromium
copy .env.example .env          # then put your own keys in .env
streamlit run app.py
```

### المفاتيح · Keys (`.env`)
| المتغير | الاستخدام |
|---|---|
| `GEMINI_API_KEY` | النموذج الأساسي للنص والرؤية (Google AI Studio، مجاني) |
| `OPENROUTER_API_KEY` | احتياطي سحابي بنماذج مجانية |
| `OLLAMA_BASE_URL` | احتياطي محلي أخير (اختياري) |
| `APP_ACCESS_CODE` | اختياري: إذا ضُبط، يُقفل التحليل الحي برمز (للنشر العام) |

### تصدير PDF على ويندوز · PDF export on Windows
يحتاج WeasyPrint مكتبات Pango/GTK من النظام. على ويندوز ثبّتها كما في [دليل WeasyPrint](https://doc.courtbouillon.org/weasyprint/stable/first_steps.html#windows). دون هذه المكتبات يُصدَّر التقرير بصيغة HTML مستقلة بدل PDF. على Linux، ومنه نسخة Hugging Face، يعمل PDF مباشرة.

WeasyPrint needs the Pango/GTK system libraries. Without them the report downloads as a standalone HTML file instead of a PDF.

## الوثائق · Documentation
- [SPEC.md](SPEC.md): وصف النظام ومسار العمل ومقاييس التقييم.
- [requirements.md](requirements.md): المتطلبات الوظيفية وغير الوظيفية.
- [design.md](design.md): بنية LangGraph ومخطط الحالة ومنطق الكاش وتحليل الموقف.

## ملاحظات · Notes
- كل الدرجات الجنائية تقديرات احتمالية وليست أحكاماً قاطعة.
- الخطان العربيان Amiri وCairo في `exporter/fonts/` مرخّصان بـ SIL Open Font License، وملفا الرخصة مرفقان معهما.
