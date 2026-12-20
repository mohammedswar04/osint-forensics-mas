# منصة التحقق الجنائي الرقمي · OSINT Forensics MAS

نظام متعدد الوكلاء (مشروع تخرج) يتحقق من مصدر صورة إخبارية والادعاء المرافق لها. يبدأ بتحليل الموقف لفهم نوع المنشور وما يجب التحقق منه، ثم يشغّل الفحوص ذات الصلة فقط:
- **التحليل الجنائي للصورة:** FFT، ومصنّف ViT، وفحص EXIF/C2PA، ومقارنة الصورة منطقةً منطقة بنسختها الأقدم التي تجدها المصادر المفتوحة (بدلاً من ELA).
- **التتبع في المصادر المفتوحة:** بحث عربي وإنجليزي، ومطابقة بالبصمة pHash، وأرشيف Wayback.
- **التحقق من نص الخبر:** يقرأ الحقائق فقط بعد حذف الكلمات الإضافية والمثيرة، ويطابقها بقواعد تدقيق الحقائق والأخبار.
- **تحيّز القنوات:** تقييمات AllSides لتحيّز وسائل الإعلام (رخصة CC BY-NC 4.0) تدخل وزناً محدوداً في الحساب، ولا تحدد الحكم وحدها.
- **ملكية القنوات:** مالك الجهة الناشرة من Wikidata، يُعرض معلومة سياقية مع تنبيه عند تضارب المصالح، وتُعدّ القنوات ذات المالك الواحد مصدراً واحداً. لا يغيّر الحكم ولا نسبة الخطورة.

بعدها تتحول نتائج الفحوص إلى مصفوفة أدلة مقابل فرضيات متنافسة، ويعترض فريق أحمر على الأدلة الداعمة للحكم المتصدر، ثم تحسب قواعد ثابتة الحكم بإحدى ست فئات: صحيحة، مضللة (خارج السياق)، معدّلة رقمياً، مفبركة بالذكاء الاصطناعي، خبر كاذب، غير حاسمة. ويجيب التقرير عن ثلاثة أسئلة: هل نص الخبر صحيح؟ هل الصورة مولّدة أو معدّلة؟ هل الصورة تخص هذا الخبر فعلاً؟ يكتب النموذج اللغوي التقرير العربي فقط ولا يغيّر الحكم. نسبة الخطورة معادلة ثابتة لكل الأخبار: صحة النص 40%، الصورة مولّدة أو معدّلة 25%، الصورة تخص الخبر 25%، تحيّز الجهة الناشرة 10%.

A multi-agent system (graduation thesis) that verifies the provenance of a news image together with its claim. A situation analysis decides what kind of post it is and which checks apply. Pixel forensics, open-source tracing and verification of the post's facts (filler words removed) then run in parallel, and their findings become an evidence matrix over competing hypotheses. A red team challenges the evidence behind the leading verdict, fixed rules compute the verdict, and the language model only writes the Arabic report. A fixed weighted formula gives the risk score (text 40%, image AI/edited 25%, image belongs to the post 25%, outlet bias from AllSides ratings 10%).

## التجربة على الإنترنت · Live demo
- **وضع العرض الآمن:** متاح لأي زائر، ويعرض حالتين جاهزتين دون استهلاك أي مفتاح.
- **التحليل الحي** (رفع صورة أو رابط منشور): يتطلب رمز وصول، لأن مفاتيح النماذج المجانية محدودة الحصة.

## التشغيل على GitHub Codespaces مجاناً · Run on GitHub Codespaces
الحساب الشخصي على GitHub يعطي شهرياً 120 ساعة نواة مجانية، أي نحو 60 ساعة تشغيل بالجهاز ثنائي النواة المستخدم هنا. لا يُحتسب الوقت إلا أثناء عمل الـ Codespace، فأوقفه حين لا تحتاجه.

الإعداد في `.devcontainer/` يثبّت كل شيء عند الإنشاء (يستغرق 10–15 دقيقة أول مرة)، ثم يشغّل التطبيق تلقائياً على المنفذ 8501 في كل مرة يبدأ فيها الـ Codespace.

**الأسرار:** تُضاف مرة واحدة من github.com/settings/codespaces ← Codespaces secrets، وتُتاح لهذا المستودع:
`GEMINI_API_KEY` و`OPENROUTER_API_KEY` و`APP_ACCESS_CODE`.

**لوحة التحكم على ويندوز:** نافذة صغيرة تشغّل الموقع وتطفئه وتفتحه، على جهازك وعلى الـ Codespace. ثبّت اختصارها على سطح المكتب مرة واحدة:

```powershell
powershell -ExecutionPolicy Bypass -File launcher\install_shortcut.ps1
```

**من سطر الأوامر** (من مجلد المشروع في PowerShell):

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
gh codespace ssh -c <name> -- tail -f /tmp/app.log        # سجل التطبيق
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
python -m agents.image_text setup   # نماذج قراءة النص في الصورة (~100 MB) مرة واحدة
copy .env.example .env          # then put your own keys in .env
python -m web.app              # الواجهة (Flask) على http://127.0.0.1:8600
```

### المفاتيح · Keys (`.env`)
| المتغير | الاستخدام |
|---|---|
| `GEMINI_API_KEY` | النموذج الأساسي للنص والرؤية (Google AI Studio، مجاني) |
| `CLOUDFLARE_API_TOKEN` و`CLOUDFLARE_ACCOUNT_ID` | Cloudflare Workers AI (مجاني): الاستدلال (gpt-oss-120b)، وGemma 4 بديل احتياطي للمهام الخفيفة والصور |
| `OPENROUTER_API_KEY` | الاحتياطي الأخير بنماذج مجانية |
| `APP_ACCESS_CODE` | اختياري: إذا ضُبط، يُقفل التحليل الحي برمز (للنشر العام) |
| `ADMIN_CODE` | اختياري: رمز لوحة الإدارة `/admin` (كل التحقيقات واختيار القضايا المحفوظة). دونه تفتح اللوحة من الجهاز نفسه فقط |

### تصدير PDF على ويندوز · PDF export on Windows
يحتاج WeasyPrint مكتبات Pango/GTK من النظام. على ويندوز ثبّتها كما في [دليل WeasyPrint](https://doc.courtbouillon.org/weasyprint/stable/first_steps.html#windows). دون هذه المكتبات يُصدَّر التقرير بصيغة HTML مستقلة بدل PDF. على Linux، ومنه نسخة Hugging Face، يعمل PDF مباشرة.

WeasyPrint needs the Pango/GTK system libraries. Without them the report downloads as a standalone HTML file instead of a PDF.

## الوثائق · Documentation
- [SPEC.md](SPEC.md): وصف النظام ومسار العمل ومقاييس التقييم.
- [requirements.md](requirements.md): المتطلبات الوظيفية وغير الوظيفية.
- [design.md](design.md): بنية LangGraph ومخطط الحالة ومنطق الكاش وتحليل الموقف.

## ملاحظات · Notes
- فحص الصورة اختياري: ضع علامة على «افحص الصورة أيضاً» لتشغيله. دونه يُتحقق من النص وتُتتبَّع القصة في المصادر المفتوحة فقط، وهو أسرع. The image check is optional (box "افحص الصورة أيضاً", off by default); without it the text is verified and the story is traced by OSINT.
- الصورة المرفوعة من الجهاز لا تُنشر إلا إذا وافقت: يظهر مع فحص الصورة مربع «أوافق على نشر الصورة مؤقتاً للبحث عنها» (مغلق في البداية). عند الموافقة تُرفع نسخة بلا بيانات وصفية إلى tmpfiles.org برابط عشوائي مدته 60 ثانية، ويُبحث بها في Google Lens عبر Serper (يلزم `SERPER_API_KEY`). An uploaded image is published only with your consent (box off by default): a metadata-free copy on a random tmpfiles.org link that expires after 60 seconds, searched with Google Lens through Serper.
- كل الدرجات الجنائية تقديرات احتمالية وليست أحكاماً قاطعة.
- عناوين الموقع بخط «ثمانية للعناوين» (Thmanyah Serif Display)، المستخدم بإذن من ثمانية لعرض واجهة المشروع. ملفاته **غير مرفقة** ولا يجوز إضافتها إلى المستودع أو إعادة توزيعها. لإظهاره عند تشغيل المشروع، حمّله بنفسك من [موقعه الرسمي](https://font.thmanyah.com/)، وحوّل ملفاته إلى WOFF2، وضعها في `web/static/fonts/thmanyah/` بالأسماء `thmanyahserifdisplay-Regular.woff2` و`-Medium` و`-Bold` و`-Black`. ودونه تظهر العناوين بخط Reem Kufi.
- الخطان العربيان Amiri وCairo في `exporter/fonts/` مرخّصان بـ SIL Open Font License، وملفا الرخصة مرفقان معهما.
