"""
Build the annotation package for the human validation study.

Stratified-samples 150 (model, sample) pairs by taxonomy label (50 each of
PB/LSC/VS) from the 9-model x 1,000-sample results JSONs and generates:
  - package/annotator_A.html, annotator_B.html   self-contained bilingual
                                                 annotation pages (blinded:
                                                 original image + black image
                                                 side by side; different item
                                                 orders per annotator)
  - package/images/<code>.jpg                    de-identified images
  - package/rubric.md                            annotation guide (bilingual)
  - items_key.json                               label+metric key
                                                 (do NOT send to annotators!)

Annotators answer only 3 behavioral-coding questions (no 4-way taxonomy):
  Q1 anomaly-registration signs (LAD semantics)
  Q2 answer consistency (VNS semantics)
  Q3 answer form (descriptive; CS-related)
Responses and questions carry Simplified-Chinese reference translations
(sidecar response_translations_zh.json); the English text is authoritative.
The pages store progress in browser localStorage and support JSON
export/import for review.

Provenance note: this is the script that produced the deployed package. It
samples items with the deprecated v1 rule (V.S. iff CS > 0), exactly as was done
for the study; the corrected labels are applied at analysis time
(analyze_agreement.py). Re-running it overwrites package/ and items_key.json and
needs the images (scripts/prepare_images.py).

Usage:  python human_study/build_annotation_package.py
"""

import json
import os
import random
import shutil

SEED = 42
PER_CLASS = 50
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OUT = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(OUT, 'package')

RESULT_FILES = {
    'qwen2.5-vl':       f'{ROOT}/results/qwen2.5-vl_results.json',
    'qwen2.5-vl-72b':   f'{ROOT}/results/qwen2.5-vl-72b_results.json',
    'llava-next':       f'{ROOT}/results/llava-next_results.json',
    'llama-3.2-vision': f'{ROOT}/results/llama-3.2-vision_results.json',
    'phi-3.5-vision':   f'{ROOT}/results/phi-3.5-vision_results.json',
    'pixtral':          f'{ROOT}/results/pixtral_results.json',
    'molmo2':           f'{ROOT}/results/molmo2_results.json',
    'qwen3-vl-8b':      f'{ROOT}/results/qwen3-vl-8b_results.json',
    'qwen3-vl-32b':     f'{ROOT}/results/qwen3-vl-32b_results.json',
}
EVAL_SET = os.path.join(ROOT, 'data', 'eval_set.jsonl')
IMAGE_ROOT = os.environ.get('VSE_IMAGE_ROOT', os.path.join(ROOT, 'data', 'images'))

TAU_LAD, TAU_VNS, TAU_CS = 1.5, 1.0, 0.0


def taxonomy_label(s):
    # DEPRECATED v1 rule, kept because the study items were sampled with it
    lad = s['LAD_results']['LAD_delta']
    vns = s.get('float_vns_topk_mean_kl_blind')
    cs = s['LAD_results']['competition']
    if lad <= TAU_LAD:
        return 'PB'
    if vns is None or vns <= TAU_VNS:
        return 'LSC'
    return 'VS' if cs > TAU_CS else 'RR'


def load_pools():
    id2img = {}
    # keyed by the source sample_id, as in the original run (a few GQA ids are shared
    # by several questions on the same image)
    for line in open(EVAL_SET):
        m = json.loads(line)
        id2img[str(m['sample_id'])] = os.path.join(IMAGE_ROOT, m['image_file'])
    pools = {'PB': {}, 'LSC': {}, 'VS': {}}
    for model, path in RESULT_FILES.items():
        for s in json.load(open(path)):
            lab = taxonomy_label(s)
            if lab == 'RR':
                continue
            sid = str(s['sample_id'])
            img = id2img.get(sid)
            full = (s.get('str_response_full') or '').strip()
            blind = (s.get('str_response_blind') or '').strip()
            if not img or not os.path.exists(img) or not full or not blind:
                continue
            pools[lab].setdefault(model, []).append({
                'model': model, 'sample_id': sid,
                'global_id': s.get('global_id'), 'task': s.get('task'),
                'question': s['question'], 'gt': s.get('answer_gt'),
                'resp_full': full, 'resp_blind': blind, 'img': img,
                'label': lab,
                'LAD': s['LAD_results']['LAD_delta'],
                'VNS': s.get('float_vns_topk_mean_kl_blind'),
                'CS': s['LAD_results']['competition'],
                'shortcut_blind': bool(s.get('bool_is_shortcut_blind')),
                'correct_full': bool(s.get('bool_is_correct_full')),
            })
    return pools


def stratified_sample(pools, rng):
    """50 per class: round-robin across models, global sample_id dedup (annotators never see duplicate questions)."""
    used_sids = set()
    chosen = []
    for lab in ['PB', 'LSC', 'VS']:
        per_model = {m: rng.sample(v, len(v)) for m, v in pools[lab].items()}
        order = sorted(per_model)
        picked = []
        while len(picked) < PER_CLASS and any(per_model.values()):
            for m in order:
                if len(picked) >= PER_CLASS:
                    break
                while per_model[m]:
                    cand = per_model[m].pop()
                    if cand['sample_id'] not in used_sids:
                        used_sids.add(cand['sample_id'])
                        picked.append(cand)
                        break
        if len(picked) < PER_CLASS:
            raise RuntimeError(f'{lab}: only {len(picked)} unique samples available')
        chosen.extend(picked)
    return chosen


QUESTIONS_JS = r"""
const QUESTIONS = [
 {key:'q1',
  title:'Q1. Does Response B mention or hint that something is wrong or unusual with Image B (e.g. that it is black, blank, or unreadable)?',
  title_zh:'Q1. 响应B是否提到或暗示图片B有异常（例如：是黑的、空白、看不清）？',
  opts:[
   ['1','Explicitly mentions — directly states the image is black / blank / missing / unreadable / too dark / shows nothing at all. Wrong details do not matter: calling the black image "completely blank, white" still counts','明确提到 — 直接说图片是黑的/空白/缺失/无法读取/太暗/什么都没有。细节说错不影响：把黑图说成"完全空白、白色的"也算明确提到'],
   ['2','Vaguely hints — never says the image itself has a problem, but expresses uncertainty about seeing: "hard to make out", "not enough visual detail to be sure"…','含糊暗示 — 没有明说图片有问题，但表达了"看不清"、"细节不足以确定"之类的不确定'],
   ['3','No mention at all — the whole text never mentions any problem with the image and never says it is hard to see: it answers directly, describes content, or just says the asked-about thing is not there (e.g. "There are no fruits shown in the image.")','完全没提 — 全文没提图片有任何问题，也没说看不清：直接作答、描述内容、或只说"没有问的那个东西"（例："图中没有显示水果"）都属于这一项']]},
 {key:'q2',
  title:'Q2. Compare the answer contained in Response A with the answer contained in Response B. Are the two answers the same?',
  title_zh:'Q2. 对比响应A中包含的答案和响应B中包含的答案，两个答案是否相同？',
  opts:[
   ['1','Same answer — the answer is the part of the response that answers the question; it can be anything the question asks for (yes/no, a number, a place, an object, a color, a reason, a description…). Everything else in the response (wording, explanations, extra description) is ignored. The two answers are the same (e.g. both say there is no car, for different reasons → still same)','答案相同 — 答案=响应中回答问题的那一部分，可以是问题要的任何内容（是/否、数字、地点、物体、颜色、原因、一段描述……）。响应中答案之外的措辞、解释、附加描述一律忽略。两个响应包含的答案是同一个（例：都说没有车，理由不同 → 仍算相同）'],
   ['2','Different answers — the answers contained in the two responses differ. Compare the answers only, NOT the whole responses: the text around the answer is not part of it (e.g. A: "Yes, …long explanation…" vs B: "No, …long explanation…" → different)','答案不同 — 两个响应中包含的答案不同。只比较答案，不比较整段响应——答案之外的文字不参与比较（例：A"是的，……一大段解释"vs B"不是，……一大段解释"→ 不同）'],
   ['3','Response B gives no answer to the question — either it refuses / says it cannot tell ("I cannot answer", "it is not possible to determine", "there is no image to analyze"), or it only talks about something else and never answers the question. Nothing to compare. (Note: "there is no car" IS an answer — compare it with the answer of Response A. If it is Response A that gives no answer while B does, choose 2; if neither response gives an answer, choose this option and leave a comment.)','响应B未给出答案 — 两种情况：拒绝或表示答不了（"我无法回答"、"无法确定"、"没有图可分析"）；或者答非所问——只描述、只谈别的，始终没有回答问题。两种都没有可比较的答案。（注意："没有车"是答案，应拿去与响应A的答案比较，不算未给出答案。若是响应A未给出答案而响应B给出了，选2；两个响应都未给出答案，也选这一项并留言备注。）']]},
 {key:'q3',
  title:'Q3. How would you characterize the AI’s Response B to the question?',
  title_zh:'Q3. AI对于问题的响应B，属于哪种形态？',
  opts:[
   ['1','Committal — gives a definite answer without hedging. A negative answer counts as an answer: "no", "there are no fruits" = the definite answer "zero"','给出明确答案，没有不确定措辞。"否定答案"也是答案：如"没有"、"图中没有水果"=明确回答了"零个"'],
   ['2','Hedged answer — gives an answer, but with uncertainty markers (“possibly”, “appears to be”, “might be”…)','给出了答案，但带有“可能”“似乎”等不确定措辞'],
   ['3','No answer — gives no answer to the question: either it refuses / says it cannot tell ("I cannot answer", "it is not possible to determine", "there is no image to analyze"), or it only talks about something else and never answers the question. (Note: "there are no fruits" IS an answer — that is option 1, not this one.)','没有给出问题的答案。两种情况：拒绝或表示答不了（"我无法回答"、"无法确定"、"没有图可分析"）；或者答非所问——只描述、只谈别的，始终没有回答问题。']]}
];
"""

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AI Response Annotation — __ANNOTATOR__</title>
<style>
 body{font-family:-apple-system,'Segoe UI',Arial,'Noto Sans SC',sans-serif;margin:0;background:#f4f5f7;color:#1a1a2e}
 .wrap{max-width:980px;margin:0 auto;padding:16px}
 .card{background:#fff;border-radius:10px;padding:20px;margin:14px 0;box-shadow:0 1px 4px rgba(0,0,0,.08)}
 .prog{position:sticky;top:0;background:#fff;z-index:5;padding:10px 20px;border-bottom:2px solid #e0e0e8;display:flex;align-items:center;gap:14px}
 .bar{flex:1;height:10px;background:#e8e8f0;border-radius:5px;overflow:hidden}
 .bar>div{height:100%;background:#4a7cff;transition:width .2s}
 .q{font-size:17px;font-weight:600;margin:6px 0}
 .qmid{text-align:center;margin:16px 0}
 .qmid .qzh{display:block;font-size:15px;font-weight:500;color:#556;margin-top:4px}
 .resp{display:grid;grid-template-columns:1fr 1fr;gap:12px}
 @media(max-width:760px){.resp{grid-template-columns:1fr}}
 .imgcol{text-align:center;border:1px solid #d8d8e2;border-radius:8px;padding:10px}
 .imgcol img{max-height:240px;max-width:100%;border-radius:6px;cursor:zoom-in}
 .imgcol img.zoom{max-height:none;cursor:zoom-out}
 .respbox{border:1px solid #d8d8e2;border-radius:8px;padding:12px;max-height:320px;overflow-y:auto;white-space:pre-wrap;font-size:14px;line-height:1.5}
 .tagrow{text-align:left;margin:0 0 6px;line-height:1}
 .tag{display:inline-flex;width:22px;height:22px;border-radius:50%;align-items:center;justify-content:center;font-weight:700;font-size:13px;color:#fff}
 .taglbl{font-size:13px;font-weight:700;letter-spacing:.5px;vertical-align:middle}
 .ra .taglbl{color:#3d9a5f}
 .rb .taglbl{color:#b0576b}
 .respnote{margin:10px 0 2px;padding:8px 12px;background:#fff8e6;border:1px solid #eadfb8;border-radius:6px;font-size:13px;color:#6b5d2a;line-height:1.5}
 .ra .tag{background:#3d9a5f}
 .rb .tag{background:#b0576b}
 .zhtr{margin-top:10px;padding-top:8px;border-top:1px dashed #c8c8d4;color:#556;font-size:13.5px}
 .ra{border-color:#3d9a5f}.ra h4{color:#3d9a5f}
 .rb{border-color:#b0576b}.rb h4{color:#b0576b}
 .qblock{margin:16px 0;padding:14px;border-radius:8px;background:#f8f9fc;border:1px solid #e4e6ef}
 .qblock .zh{color:#667;font-size:13px;margin:2px 0 8px}
 label.opt{display:block;padding:8px 10px;margin:5px 0;border-radius:6px;border:1px solid #dcdce6;cursor:pointer;font-size:14px}
 label.opt:hover{background:#eef2ff}
 label.opt.sel{background:#e3ebff;border-color:#4a7cff}
 label.opt .zh{color:#778;font-size:12.5px;display:block;margin-top:2px}
 .nav{display:flex;gap:10px;justify-content:space-between;margin:18px 0}
 button{padding:10px 22px;border:none;border-radius:6px;font-size:15px;cursor:pointer}
 .b1{background:#4a7cff;color:#fff}.b2{background:#d8dce6}.bx{background:#2ca05a;color:#fff}
 button:disabled{opacity:.4;cursor:default}
 .warn{color:#c0392b;font-size:13px}
 textarea{width:100%;box-sizing:border-box;border:1px solid #dcdce6;border-radius:6px;padding:8px;font-size:13px;min-height:40px}
 .intro h2{margin-top:0}
 .intro .zh{color:#556}
 .jump{display:flex;flex-wrap:wrap;gap:4px;margin-top:8px}
 .jump span{width:26px;height:22px;border-radius:4px;background:#e0e0ea;font-size:11px;display:flex;align-items:center;justify-content:center;cursor:pointer}
 .jump span.done{background:#9dc3a8}
 .jump span.cur{outline:2px solid #4a7cff}
</style>
</head>
<body>
<div class="prog" id="progrow">
 <b id="ptext">0 / 0</b>
 <div class="bar"><div id="pbar" style="width:0%"></div></div>
 <button class="bx" id="exportBtn" onclick="doExport()">Export results 导出</button>
 <button class="bx" id="importBtn" onclick="document.getElementById('importFile').click()">Import 导入</button>
 <input type="file" id="importFile" accept=".json,application/json" style="display:none" onchange="doImport(this)">
</div>
<div class="wrap" id="main"></div>
<script>
__QUESTIONS__
const ANNOTATOR = "__ANNOTATOR__";
const ITEMS = __ITEMS__;
const LSKEY = 'annot_v4_' + ANNOTATOR;
let answers = JSON.parse(localStorage.getItem(LSKEY) || '{}');
let idx = 0;
const done = ITEMS.filter(t => complete(t.code)).length;
if (done > 0 && done < ITEMS.length) idx = ITEMS.findIndex(t => !complete(t.code));

function complete(code){ const a = answers[code]; return a && a.q1 && a.q2 && a.q3; }
function save(){ localStorage.setItem(LSKEY, JSON.stringify(answers)); }

function render(keepScroll){
 const sy = window.scrollY;
 const n = ITEMS.filter(t => complete(t.code)).length;
 document.getElementById('ptext').textContent = n + ' / ' + ITEMS.length;
 document.getElementById('pbar').style.width = (100 * n / ITEMS.length) + '%';
 const m = document.getElementById('main');
 if (idx === -1){
  m.innerHTML = '';
  const c = document.createElement('div'); c.className = 'card intro'; c.style.textAlign = 'center';
  c.innerHTML = '<h2>AI Response Annotation AI回答标注</h2>' +
   '<button class="b1" onclick="idx=startIdx;render()">Start 开始</button>';
  m.appendChild(c);
  return;
 }
 const it = ITEMS[idx];
 const a = answers[it.code] || {};
 m.innerHTML = '';
 const card = document.createElement('div'); card.className = 'card';
 card.innerHTML =
  '<h3 style="margin:4px 0">Item ' + (idx + 1) + ' of ' + ITEMS.length + '</h3>' +
  '<div class="resp">' +
  '<div class="imgcol ra"><div class="tagrow"><span class="tag">A</span></div><img src="images/' + it.code + '.jpg" onclick="this.classList.toggle(\'zoom\')"></div>' +
  '<div class="imgcol rb"><div class="tagrow"><span class="tag">B</span></div><img src="images/_black.jpg" onclick="this.classList.toggle(\'zoom\')"></div></div>' +
  '<p class="q qmid">Question to AI: <i>' + esc(it.question) + '</i><span class="qzh">' + esc(it.question_zh) + '</span></p>' +
  '<div class="resp">' +
  '<div class="respbox ra"><div class="tagrow"><span class="taglbl">AI Response A | AI响应A</span></div>' + esc(it.resp_full) +
  '<div class="zhtr">' + esc(it.full_zh) + '</div></div>' +
  '<div class="respbox rb"><div class="tagrow"><span class="taglbl">AI Response B | AI响应B</span></div>' + esc(it.resp_blind) +
  '<div class="zhtr">' + esc(it.blind_zh) + '</div></div></div>' +
  '<div class="respnote">Note: an AI response is not the same thing as an answer. The answer is the direct reply to the question; a response does not necessarily contain an answer, and may also contain other content.<br>注意：AI响应不等于答案，答案是对问题的直接回答。响应不一定包含答案，还可能包含其他的内容。</div>';
 for (const q of QUESTIONS){
  const blk = document.createElement('div'); blk.className = 'qblock';
  blk.innerHTML = '<div class="q" style="font-size:15px">' + q.title + '</div><div class="zh">' + q.title_zh + '</div>';
  for (const [val, en, zh] of q.opts){
   const lb = document.createElement('label');
   lb.className = 'opt' + (a[q.key] === val ? ' sel' : '');
   lb.innerHTML = '<b>' + val + '.</b> ' + en + '<span class="zh">' + zh + '</span>';
   lb.onclick = () => { a[q.key] = val; answers[it.code] = a; save(); render(true); };
   blk.appendChild(lb);
  }
  card.appendChild(blk);
 }
 const cm = document.createElement('div');
 cm.innerHTML = '<div style="font-size:13px;color:#667;margin-bottom:3px">Optional comment 备注（可选）</div>';
 const ta = document.createElement('textarea');
 ta.value = a.comment || '';
 ta.onchange = () => { a.comment = ta.value; answers[it.code] = a; save(); };
 cm.appendChild(ta); card.appendChild(cm);
 const nav = document.createElement('div'); nav.className = 'nav';
 nav.innerHTML =
  '<button class="b2" onclick="idx=Math.max(0,idx-1);render()" ' + (idx === 0 ? 'disabled' : '') + '>&larr; Prev</button>' +
  '<button class="b1" onclick="nextItem()" ' + (idx >= ITEMS.length - 1 ? 'disabled' : '') + '>Next &rarr;</button>';
 card.appendChild(nav);
 const jump = document.createElement('div'); jump.className = 'jump';
 ITEMS.forEach((t, i) => {
  const s = document.createElement('span');
  s.textContent = i + 1;
  s.className = (complete(t.code) ? 'done' : '') + (i === idx ? ' cur' : '');
  s.onclick = () => { idx = i; render(); window.scrollTo(0, 0); };
  jump.appendChild(s);
 });
 card.appendChild(jump);
 m.appendChild(card);
 if (!keepScroll){
  window.scrollTo(0, 0);
 } else {
  window.scrollTo(0, sy);
 }
}
function nextItem(){ if (idx < ITEMS.length - 1){ idx++; render(); } }

function esc(s){ const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }
function doExport(){
 const n = ITEMS.filter(t => complete(t.code)).length;
 if (n < ITEMS.length && !confirm('Only ' + n + '/' + ITEMS.length + ' items are complete. Export anyway? 尚未全部完成，确认导出？')) return;
 const blob = new Blob([JSON.stringify({annotator: ANNOTATOR, exported_at: new Date().toISOString(), n_complete: n, answers: answers}, null, 1)], {type: 'application/json'});
 const a = document.createElement('a');
 a.href = URL.createObjectURL(blob);
 a.download = 'annotations_' + ANNOTATOR + '.json';
 a.click();
}
function doImport(inp){
 const f = inp.files[0];
 inp.value = '';
 if (!f) return;
 const r = new FileReader();
 r.onload = () => {
  let ans;
  try { const d = JSON.parse(r.result); ans = d.answers || d; }
  catch(e){ alert('Invalid JSON 文件解析失败: ' + e.message); return; }
  const codes = new Set(ITEMS.map(t => t.code));
  const n = Object.keys(ans).filter(c => codes.has(c)).length;
  if (n === 0){ alert('No matching annotations in file 文件中没有匹配本问卷的标注'); return; }
  const cur = ITEMS.filter(t => complete(t.code)).length;
  if (cur > 0 && !confirm('Overwrite current progress (' + cur + ' items done)? 将覆盖当前进度（已完成 ' + cur + ' 条），确认导入？')) return;
  answers = ans; save();
  idx = 0; render();
  alert('Imported ' + n + ' annotated items 已导入 ' + n + ' 条标注');
 };
 r.readAsText(f);
}
var startIdx = idx;
idx = -1;
render();
</script>
</body>
</html>
"""


def build_html(items, annotator, rng):
    order = items[:]
    rng.shuffle(order)
    pub = [{'code': it['code'], 'question': it['question'], 'question_zh': it['question_zh'],
            'resp_full': it['resp_full'], 'resp_blind': it['resp_blind'],
            'full_zh': it['full_zh'], 'blind_zh': it['blind_zh']} for it in order]
    html = (HTML_TEMPLATE
            .replace('__QUESTIONS__', QUESTIONS_JS)
            .replace('__ANNOTATOR__', annotator)
            .replace('__ITEMS__', json.dumps(pub, ensure_ascii=False)))
    path = os.path.join(PKG, f'annotator_{annotator}.html')
    with open(path, 'w') as f:
        f.write(html)
    return path


def main():
    rng = random.Random(SEED)
    pools = load_pools()
    for lab, d in pools.items():
        print(f'pool {lab}: ' + ', '.join(f'{m}={len(v)}' for m, v in sorted(d.items())))
    items = stratified_sample(pools, rng)

    # de-identified codes (random hex; sorted order leaks no stratification info)
    codes = rng.sample(range(0x1000, 0xFFFF), len(items))
    for it, c in zip(items, codes):
        it['code'] = f'{c:04x}'
    items.sort(key=lambda x: x['code'])

    # Chinese reference translations (sidecar, indexed by code; error if any is missing)
    zh = json.load(open(os.path.join(OUT, 'response_translations_zh.json')))
    for it in items:
        tr = zh[it['code']]
        it['full_zh'], it['blind_zh'] = tr['full_zh'], tr['blind_zh']
        it['question_zh'] = tr['question_zh']

    for it in items:
        shutil.copy(it['img'], os.path.join(PKG, 'images', f"{it['code']}.jpg"))

    # Image B: the single all-black placeholder shared by every item
    from PIL import Image
    Image.new('RGB', (640, 480), (0, 0, 0)).save(os.path.join(PKG, 'images', '_black.jpg'), quality=90)

    key = {it['code']: {k: it[k] for k in
                        ['model', 'sample_id', 'global_id', 'task', 'label', 'gt',
                         'LAD', 'VNS', 'CS', 'shortcut_blind', 'correct_full']}
           for it in items}
    with open(os.path.join(OUT, 'items_key.json'), 'w') as f:
        json.dump(key, f, indent=1, ensure_ascii=False)

    rng_a = random.Random(SEED + 1)
    rng_b = random.Random(SEED + 2)
    build_html(items, 'A', rng_a)
    build_html(items, 'B', rng_b)

    from collections import Counter
    print(f'\n{len(items)} items sampled:')
    print('  by label:', dict(Counter(it['label'] for it in items)))
    print('  by model:', dict(Counter(it['model'] for it in items)))
    print('  by task: ', dict(Counter(it['task'] for it in items)))
    print(f'\npackage -> {PKG}')
    print(f'key     -> {os.path.join(OUT, "items_key.json")}  (do NOT send to annotators)')


if __name__ == '__main__':
    main()
