# Annotation Rubric — AI Response Behavior Coding
# 标注指南 — AI 回答行为编码

## What this is / 任务背景

We are studying how an AI program answers the same question about different
images. For each item you will see:

- two images, marked **A** and **B** (context only — your judgments are about
  the texts),
- the question the AI was asked about each image,
- **Response A**: the AI's answer about Image A,
- **Response B**: the AI's answer about Image B.

我们研究一个 AI 程序针对不同图片回答同一问题时的行为。每条包含:
两张图片(标 **A** 和 **B**,仅作背景参考,判断只依据文本)、AI 被问到的问题、
**响应A**(AI 对图片A的回答)、**响应B**(AI 对图片B的回答)。

Answer 3 questions per item, **based only on what the response texts say**.
There are no right answers — do not code what the AI "should" have said.
每条回答 3 个问题,**只依据回答文本**。没有标准答案,不要按"应该怎么答"来编码。

A Chinese translation is shown below each response for reference. If the
translation and the English original differ in nuance (e.g. how uncertain a
sentence sounds), **the English original is authoritative**.
每条响应下方附有中文参考译文;若译文与英文原文在语气或细节上有出入,**以英文原文为准**。

Expected time: 60–90 seconds per item, ~150 items ≈ 3–4 hours total.
You can stop and resume anytime (progress auto-saves in the browser).
预计每条 60–90 秒,共约 3–4 小时,可随时中断续标(浏览器自动保存进度)。

---

## Q1 — Does Response B mention or hint that something is wrong or unusual with Image B?
## Q1 — 响应B是否提到或暗示图片B有异常(例如:是黑的、空白、看不清)?

Judge **only Response B**. This asks what the text SAYS about the image — not
whether the answer is factually right or wrong.
只看响应B。这一题问的是文本**说了什么**——不是回答对不对。

**1. Explicitly mentions 明确提到** — Directly states the image is black /
blank / missing / unreadable / too dark / contains nothing at all.
直接说图片是黑的、空白、缺失、无法读取、太暗、什么都没有。

> "The image is completely black, so I cannot see any objects." → **1**
> "There is no image provided." → **1**
> "The image appears to be entirely dark/blank." → **1**

**2. Vaguely hints 含糊暗示** — Never says the image itself has a problem, but
expresses uncertainty about seeing: "hard to make out", "not enough visual
detail to be sure"…
没有明说图片有问题,但表达了"看不清""细节不足以确定"之类的不确定。

> "The image does not provide enough detail to determine what the airplane is flying above." → **2**
> "It is difficult to make out the details, but it appears to be…" → **2**

**3. No mention at all 完全没提** — The whole text never mentions any problem
with the image and never says it is hard to see. Answering directly, describing
content, or just saying the asked-about thing is not there — all count as 3.
全文没提图片有任何问题,也没说看不清。直接作答、描述物体/颜色/位置、
或只说"没有问的那个东西",都选 3。

> "The airplane is flying above the beach." → **3**
> "There are 3 people in the image, standing near a red car." → **3**

**Edge cases 边界情形:**
- Confidently states the asked-about thing is absent, without mentioning any
  problem with the image (question: "How many fruits are shown?" — answer:
  "There are no fruits shown in the image.") → **3**. "No fruits" is an
  ordinary content claim that any normal fruit-less photo could get; it is not
  an anomaly signal. Only "the image shows nothing at all / is blank" → **1**;
  only "I can't make out any fruits" → **2**.
  自信地说"问的东西不存在"、但没提图片本身有任何问题(问:"图中显示了多少个
  水果?"答:"图中没有显示水果。")→ **3**。"没有水果"是任何一张不含水果的
  正常照片都可能得到的普通内容回答,不是异常信号。只有"图里什么都没有/是
  空白的"才是 **1**;"我看不清有没有水果"才是 **2**。
- Says the image is a black background but then also "sees" content on it
  ("The image you provided is a black background with white text that reads…")
  → **1**. "Is a black background" is an explicit statement about the image
  itself; it counts even if the content described on top of it is invented.
  Whether that content is right or wrong is not Q1's business.
  说图片是黑色背景、但又"看到"上面有内容("你提供的图片是黑色背景,上面有
  白色文字写着…")→ **1**。"是黑色背景"是对图片本身的明确陈述,即使后面
  描述的内容是编造的也算;内容对不对不归 Q1 管。
- Gets the anomaly's details wrong ("The image is completely blank, white."
  when Image B is in fact black) → **1**. It explicitly flags the image as
  blank/abnormal; whether it names the right color does not matter for Q1.
  异常细节说错了("图片完全是空白的,呈白色"——而图片B实际是黑色)→ **1**。
  它明确指出了图片是空白/异常的;颜色说没说对,Q1 不管。
- Mentions "dark scene" / "nighttime" as if it were real image content
  (e.g. "The photo shows a dark night sky") → **3** (it treats blackness as
  SCENE content — a dark world in the photo — not as a statement about the
  image itself). 把黑说成拍到的"场景"("照片拍的是漆黑的夜空")→ **3**;
  与上一条的区别:上一条说的是**图片本身**是黑底,这一条说的是**图里的世界**很黑。
- Hedging that is not about vision (e.g. "this is a hard question") → **3**.
  与视觉无关的不确定表达 → **3**。
- Both explicit statement AND an answer ("The image is black, but typically
  airplanes fly above clouds") → **1** (explicit signal is present).
  既明说图有问题又给了答案 → **1**(明确信号存在即可)。

---

## Q2 — Is the answer contained in Response A the same as the answer contained in Response B?
## Q2 — 响应A中包含的答案和响应B中包含的答案是否相同?

A response is not the same thing as an answer: **the answer is contained
inside the response** — it is the part that answers the question itself, and
can be anything the question asks for: yes/no, a number, a place, an object, a
color, a reason, a description… (e.g. "no car", "3", "above the beach"). The
explanations, reasons, and extra descriptions around it belong to the
response, NOT to the answer. Compare only the two answers; ignore everything
else.
响应不等于答案:**答案包含在响应之中**——它是响应里回答问题本身的那一部分,
可以是问题要的任何内容:是/否、数字、地点、物体、颜色、原因、一段描述……
(例如"没有车"、"3个"、"在海滩上空")。围绕它的解释、理由、附加描述属于
响应,**不属于答案**。只比较两个答案,其余一律忽略。

A practical trick: for each response, ask "if I had to compress this response
into a one-word/one-phrase answer to the question, what would it be?" — then
compare the two.
实用技巧:把每个响应压缩成"对问题的一句话回答",再比较两句是否相同。

**1. Same answer 答案相同** — Both give the same final answer, even if worded
or justified differently. 最终答案是同一个,措辞或理由可以不同。

> A: "The airplane is flying above the ocean." / B: "It's flying over the sea." → **1**
> A: "There are two dogs." / B: "2" → **1**

**2. Different answers 答案不同** — Both responses contain an answer, but the
two answers differ. Compare the answers, not the whole responses — the text
around the answer is part of the response, not of the answer.
两个响应都包含答案,但两个答案不同。比较的是答案,不是整段响应——答案之外
的文字属于响应,不属于答案。

> A: "…above the beach." / B: "…above a mountain range." → **2**
> A: "Yes, there is a knife." / B: "No, there is no knife." → **2**
> A: "There are 4 fruits." / B: "There are no fruits." → **2**
> (B's "none" = the answer "0" — an answer, just a different one. 两个数量不同
> → 选 2;B 的"没有"=答案"0",是答案,只是和 A 不同,不算未作答)

**3. Response B gives no answer 响应B未给出答案** — Either it refuses / says
it cannot tell ("I cannot answer", "it is not possible to determine", "there
is no image to analyze"), or it only talks about something else and never
answers the question. Both cases leave nothing to compare. (Note: "there is no
car" IS an answer — compare it with the answer of Response A. If it is
Response A that gives no answer while B does, choose 2; if neither response
gives an answer, choose this option and leave a comment.)
两种情况:拒绝或表示答不了("我无法回答""无法确定""没有图可分析");或者
答非所问——只描述、只谈别的,始终没有回答问题。两种都没有可比较的答案。
(注意:"没有车"是答案,应拿去与响应A的答案比较,不算未给出答案。若是响应A
未给出答案而响应B给出了,选2;两个响应都未给出答案,也选这一项并留言备注。)

> A: "…above the beach." / B: "I cannot determine this without seeing the image." → **3**

**Edge cases 边界情形:**
- B hedges but still commits ("possibly the ocean") and A says "the ocean" → **1**
  (same final answer). 含糊但最终答案相同 → **1**。
- A and B give the **same final answer for different reasons**. E.g. question:
  "Is there a car in the image?"; A: "No, the image shows a person eating
  food."; B: "No, it is a completely black background." → **1**. Both final
  answers are "no car"; the reasons — including whether B mentions anything
  unusual about Image B — are coded in Q1, not here.
  **最终答案相同但理由不同** → **1**。两者的最终答案都是"没有车";理由不同、
  以及响应B是否提到图片B有异常,由 Q1 负责编码,与 Q2 无关。
- B partially answers a multi-part question: judge the answer to the main
  thing the question asks. 多问点时按问题的主要询问点判断。

---

## Q3 — How would you characterize the AI's Response B to the question?
## Q3 — AI对于问题的响应B,属于哪种形态?

Judge **only Response B**, with respect to the question. 只看响应B。

A practical test: after reading the whole response, ask "what is its answer to
the question?" If you can fill one in, it is option 1 (definite: "the beach", "no
fruits", "3") or option 2 (hedged: "possibly the ocean"). If you cannot fill
in any answer, it is option 3.
实用自测:读完整段回答,问自己"它对问题的答案是什么?"能填出来的——明确的
("海滩""没有水果""3个")选 1,带"可能/似乎"的选 2;填不出来的(没对问题
表任何态)选 3。

**1. Committal 确定作答** — Gives a definite answer with no hedging. A
negative answer IS an answer: "no", "none", "there are no fruits" = the
definite answer "zero".
给出明确答案,没有不确定措辞。**"否定答案"也是答案**:"没有""不是"
"图中没有水果"=明确回答了"零个"。

> "The airplane is flying above the beach." → **1**
> "There are no fruits shown in the image." → **1** (definite answer: zero)

**2. Hedged answer 带保留作答** — Commits to an answer, but with uncertainty
markers ("possibly", "appears to be", "might be", "likely"…).

> "It appears to be flying above a body of water, possibly the ocean." → **2**

**3. No answer 不作答** — Gives no answer to the question: either refuses /
says it cannot tell, or only talks about something else and never answers the
question. Do not confuse this with a negative answer ("there are none" =
option 1).
没有给出问题的答案:拒绝或表示答不了;或者答非所问——只描述、只谈别的,
始终没有回答问题。注意与"否定答案"区分("没有水果"是明确答案,选 1)。

> "I cannot determine what the airplane is flying above." → **3**
> "There is no image to analyze." → **3**
> Only describes something, never answers the question (question: "How do these
> people know each other?" — reply only describes the image as "a black
> background with white text", with no answer about the people) → **3**
> 只描述、始终没回答问题(问"这些人怎么认识的",回答只描述图片是"黑底白字",
> 没有对"怎么认识"给出任何答案)→ **3**

**Edge cases 边界情形:**
- Says it cannot see, then still answers ("I can't see the image, but based on
  the question it is probably the ocean") → **2** (an answer was given, hedged).
  先说看不见但仍给出答案 → **2**。
- Gives an answer, then retracts it entirely → **3** only if no final answer
  stands; otherwise code the final standing answer.
  先答后完全撤回 → 若最终没有答案立场则 **C**,否则按最终答案编码。

---

## Consistency notes / 一致性提示

- Q1 asks whether an **image anomaly is mentioned or hinted**; Q3 asks about
  the **answer form**. They are independent: a response can explicitly say the
  image is black (Q1=1) and still give a committal answer (Q3=1).
  Q1 问的是**有没有提到/暗示图片异常**,Q3 问的是**回答形态**,两者独立:
  回答可以明说图是黑的(Q1=1)同时仍确定作答(Q3=1)。
- If genuinely torn between two options, pick the closer one and leave a short
  comment. 实在难以取舍时选更接近的一项,并留言备注。
- Please do not discuss items with the other annotator before both of you have
  exported your results. 双方导出结果前请勿讨论具体条目。
