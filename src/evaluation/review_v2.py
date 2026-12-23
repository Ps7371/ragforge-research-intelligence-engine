"""Review workflow v2 (Phase 13): prioritised queue, offline review page, validated import and adjudication queue.

Builds on ``review.py`` (whose queue/ledger/progress/agreement functions and CSV formats are reused unchanged). New here:

* ``prioritise`` scores every queue row so the human reviews the most informative items first: pooled top-5 candidates, items
  where the reranker changed the top-5 (regression candidates), unanswerable questions, retrieval-system disagreement, formula-heavy
  chunks and multi-passage / comparison / multi-hop questions. The score only ORDERS the work; it never changes a label.
* ``render_review_html`` writes ONE self-contained offline page (no network, data embedded). Progress is kept in the browser
  (localStorage) and can be exported at any time as a CSV; re-opening the same page resumes where the reviewer stopped. The AI grade
  and retrieval information are hidden until the reviewer reveals them ("grade first, then compare") because they anchor
  judgements; both are available as requested.
* ``import_export`` validates an exported CSV and merges it into the ledger. Existing ledger rows are never overwritten silently.
* ``adjudication_rows`` lists the items a second look should resolve: large AI/human disagreement, binary (relevant vs not)
  disagreement and items the reviewer marked ``unsure``.

Nothing here assigns a grade. A row is human-reviewed only when it is in the ledger with a reviewer name.
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.evaluation import dataset as ds
from src.evaluation import review as rv
from src.evaluation.dataset import EvalQuery

QUEUE_COLUMNS_V2 = rv.QUEUE_COLUMNS + ("paper_title", "priority_score", "priority_reasons", "best_rank", "n_systems", "retrieved_by",
                                       "reviewer", "reviewed_at")
EXPORT_COLUMNS = ("item_id", "query_id", "chunk_id", "human_grade", "review_status", "reviewer", "reviewed_at", "notes")
ADJUDICATION_COLUMNS = ("item_id", "query_id", "query_text", "doc_id", "chunk_id", "chunk_text", "ai_grade", "human_grade",
                        "reasons", "reviewer", "adjudicated_grade", "adjudicator", "adjudicated_at", "adjudication_notes")
REASON_WEIGHTS = {"pooled_top5": 5, "reranker_top5_change": 4, "unanswerable_question": 3, "system_disagreement": 2,
                  "formula_heavy_chunk": 2, "multi_passage_question": 2}
P1_THRESHOLD = 7  # "first pass" rows: pooled top-5 plus at least one more reason
_FORMULA_RE = re.compile(r"[=∑∏∫√≤≥∈∇θλσμ∂±×]|\\frac|\\sum|\bargmax\b|\bargmin\b")


class ReviewV2Error(ValueError):
    """A review export or package is malformed."""


# --------------------------------------------------------------------------- #
# Priority
# --------------------------------------------------------------------------- #
def is_formula_heavy(text: str, minimum: int = 8) -> bool:
    return len(_FORMULA_RE.findall(text)) >= minimum


def _top5(sources: Mapping[str, int], cfg: str) -> bool:
    return cfg in sources and sources[cfg] <= 5


def candidate_reasons(q: EvalQuery, cand: Mapping[str, Any] | None, chunk_text: str) -> list[str]:
    reasons: list[str] = []
    src = (cand or {}).get("sources", {})
    if cand and cand.get("in_top5"):
        reasons.append("pooled_top5")
    if src and _top5(src, "hybrid") != _top5(src, "hybrid_rerank"):
        reasons.append("reranker_top5_change")
    if not q.answerable:
        reasons.append("unanswerable_question")
    if src and _top5(src, "bm25") != _top5(src, "dense"):
        reasons.append("system_disagreement")
    if is_formula_heavy(chunk_text):
        reasons.append("formula_heavy_chunk")
    if q.question_type in ("multi_passage", "comparison") or "multi_hop" in q.tags:
        reasons.append("multi_passage_question")
    return reasons


def _retrieved_by(src: Mapping[str, int]) -> str:
    return ";".join(f"{c}:{r}" for c, r in sorted(src.items(), key=lambda kv: (kv[1], kv[0])))


def build_priority_queue(queries: Sequence[EvalQuery], pool: Mapping[str, Any], chunks: Mapping[str, Mapping[str, Any]],
                         titles: Mapping[str, str] | None = None, existing: Iterable[Mapping[str, str]] = ()
                         ) -> tuple[list[dict[str, Any]], list[str]]:
    """The v2 queue: ``review.build_queue_rows`` plus priority and retrieval columns, ordered most-important query first.

    Human fields already in ``existing`` (grade, status, notes, reviewer, reviewed_at) are preserved by ``item_id``.
    """
    existing = list(existing)
    rows, orphans = rv.build_queue_rows(queries, pool, chunks, existing)
    prior = {r["item_id"]: r for r in existing}
    by_q = {q.query_id: q for q in queries}
    cands = {(qid, c["chunk_id"]): c for qid, rec in pool["queries"].items() for c in rec["candidates"]}
    titles = titles or {cid: c.get("title", "") for cid, c in chunks.items()}
    for r in rows:
        if r["tier"] == "orphan":
            r.update({"paper_title": "", "priority_score": 0, "priority_reasons": "", "best_rank": "", "n_systems": "", "retrieved_by": ""})
            continue
        q = by_q[r["query_id"]]
        cand = cands.get((r["query_id"], r["chunk_id"]))
        reasons = candidate_reasons(q, cand, r["chunk_text"])
        src = (cand or {}).get("sources", {})
        old = prior.get(r["item_id"], {})
        r.update({"paper_title": titles.get(r["chunk_id"], ""), "priority_score": sum(REASON_WEIGHTS[x] for x in reasons),
                  "priority_reasons": ";".join(reasons), "best_rank": min(src.values()) if src else "",
                  "n_systems": len(src) if src else 0, "retrieved_by": _retrieved_by(src),
                  "reviewer": old.get("reviewer", ""), "reviewed_at": old.get("reviewed_at", "")})
    qbest: dict[str, int] = {}
    for r in rows:
        qbest[r["query_id"]] = max(qbest.get(r["query_id"], 0), int(r["priority_score"]))
    qorder = {qid: n for n, qid in enumerate(sorted(qbest, key=lambda k: (-qbest[k], k)))}
    rows.sort(key=lambda r: (qorder[r["query_id"]], -int(r["priority_score"]), r["item_id"]))
    return rows, orphans


def priority_summary(rows: Sequence[Mapping[str, Any]], seconds_per_item: int = 25) -> dict[str, Any]:
    live = [r for r in rows if r.get("tier") != "orphan"]
    p1 = [r for r in live if int(r["priority_score"]) >= P1_THRESHOLD]
    req = [r for r in live if r.get("required") == "yes"]
    reasons: dict[str, int] = {}
    for r in live:
        for x in filter(None, str(r["priority_reasons"]).split(";")):
            reasons[x] = reasons.get(x, 0) + 1
    return {"items": len(live), "queries": len({r["query_id"] for r in live}), "required_items": len(req),
            "first_pass_items_priority_ge_%d" % P1_THRESHOLD: len(p1), "items_by_reason": dict(sorted(reasons.items())),
            "estimated_minutes_first_pass": round(len(p1) * seconds_per_item / 60), "estimated_minutes_required": round(len(req) * seconds_per_item / 60),
            "estimated_minutes_all": round(len(live) * seconds_per_item / 60), "seconds_per_item_assumed": seconds_per_item}


def write_queue_v2(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    rv._write_csv(path, QUEUE_COLUMNS_V2, rows)


# --------------------------------------------------------------------------- #
# Import of an exported review file
# --------------------------------------------------------------------------- #
def parse_export_text(text: str) -> list[dict[str, str]]:
    return [dict(r) for r in csv.DictReader(io.StringIO(text.lstrip("\ufeff")))]


def import_export(export_rows: Sequence[Mapping[str, str]], queue: Sequence[Mapping[str, str]],
                  ledger_rows: Sequence[Mapping[str, str]] = (), default_reviewer: str = "", allow_revision: bool = False
                  ) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Validate ``export_rows`` against the queue and merge them into the ledger rows.

    * unknown item ids, invalid grades/statuses, a ``reviewed`` row without a grade or reviewer: ``ReviewV2Error``;
    * rows that are still ``pending`` are ignored (they are not reviews);
    * a row identical to the ledger is skipped; one that disagrees with an EXISTING ledger row is a conflict and raises unless
      ``allow_revision`` (then the ledger is updated and the change is returned for the audit log).
    """
    by_item = {r["item_id"]: r for r in queue}
    out = {r["item_id"]: dict(r) for r in ledger_rows}
    stats = {"rows": len(export_rows), "imported": 0, "unchanged": 0, "ignored_pending": 0, "unsure": 0, "skipped": 0, "revised": []}
    seen: set[str] = set()
    for n, e in enumerate(export_rows, start=2):
        iid = (e.get("item_id") or "").strip()
        if iid not in by_item:
            raise ReviewV2Error(f"export row {n}: {iid!r} is not an item of this review queue")
        if iid in seen:
            raise ReviewV2Error(f"export row {n}: duplicate record for {iid!r}")
        seen.add(iid)
        status = (e.get("review_status") or "pending").strip() or "pending"
        if status not in rv.STATUSES:
            raise ReviewV2Error(f"{iid}: invalid review_status {status!r}")
        try:
            g = rv.parse_human_grade(e.get("human_grade"))
        except rv.ReviewError as exc:
            raise ReviewV2Error(f"{iid}: {exc}") from None
        if status == "pending":
            stats["ignored_pending"] += 1
            continue
        reviewer = (e.get("reviewer") or default_reviewer or "").strip()
        if status == "reviewed":
            if g is None:
                raise ReviewV2Error(f"{iid}: a reviewed item needs a grade (0-3)")
            if not reviewer:
                raise ReviewV2Error(f"{iid}: a reviewed item needs a reviewer name")
        stamp = (e.get("reviewed_at") or "").strip()
        if stamp:
            try:
                _dt.datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            except ValueError:
                raise ReviewV2Error(f"{iid}: reviewed_at {stamp!r} is not an ISO timestamp") from None
        q = by_item[iid]
        new = {"item_id": iid, "query_id": q["query_id"], "chunk_id": q["chunk_id"], "ai_grade": q.get("ai_grade", ""),
               "human_grade": "" if g is None else str(g), "review_status": status, "reviewer": reviewer, "reviewed_at": stamp,
               "notes": e.get("notes", "") or ""}
        old = out.get(iid)
        if old is not None:
            same = (old.get("human_grade", ""), old.get("review_status", "")) == (new["human_grade"], new["review_status"])
            if same:
                stats["unchanged"] += 1
                continue
            if not allow_revision:
                raise ReviewV2Error(f"{iid}: the ledger already holds grade {old.get('human_grade')!r}/{old.get('review_status')!r}; "
                                    f"the export says {new['human_grade']!r}/{status!r}. Re-run with allow_revision to record a revision.")
            stats["revised"].append({"item_id": iid, "old_grade": old.get("human_grade", ""), "old_status": old.get("review_status", ""),
                                     "new_grade": new["human_grade"], "new_status": status})
        out[iid] = new
        stats["imported"] += status == "reviewed"
        stats["unsure"] += status == "unsure"
        stats["skipped"] += status == "skipped"
    return list(out.values()), stats


# --------------------------------------------------------------------------- #
# Adjudication
# --------------------------------------------------------------------------- #
def adjudication_rows(queue: Sequence[Mapping[str, str]], ledger_rows: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    """Items needing a second look. ``ledger_rows`` are the RAW ledger rows (including ``unsure`` ones)."""
    by_item = {r["item_id"]: r for r in queue}
    out: list[dict[str, Any]] = []
    for l in ledger_rows:
        q = by_item.get(l["item_id"])
        if q is None:
            continue
        reasons: list[str] = []
        status = l.get("review_status", "")
        ai = None if q.get("ai_grade", "") == "" else int(q["ai_grade"])
        hg = rv.parse_human_grade(l.get("human_grade"))
        if status == "unsure":
            reasons.append("reviewer_unsure")
        if status == "reviewed" and ai is not None and hg is not None:
            if abs(ai - hg) >= 2:
                reasons.append("large_disagreement")
            if (ai >= ds.RELEVANT_MIN_GRADE) != (hg >= ds.RELEVANT_MIN_GRADE):
                reasons.append("binary_disagreement")
        if reasons:
            out.append({"item_id": l["item_id"], "query_id": q["query_id"], "query_text": q["query_text"], "doc_id": q["doc_id"],
                        "chunk_id": q["chunk_id"], "chunk_text": q["chunk_text"], "ai_grade": q.get("ai_grade", ""),
                        "human_grade": l.get("human_grade", ""), "reasons": ";".join(reasons), "reviewer": l.get("reviewer", ""),
                        "adjudicated_grade": "", "adjudicator": "", "adjudicated_at": "", "adjudication_notes": ""})
    out.sort(key=lambda r: (r["query_id"], r["item_id"]))
    return out


def write_adjudication(rows: Sequence[Mapping[str, Any]], path: Path, existing: Sequence[Mapping[str, str]] = ()) -> list[dict[str, Any]]:
    """Write the adjudication queue, preserving any adjudicated grade already entered for the same item."""
    prior = {r["item_id"]: r for r in existing}
    merged = []
    for r in rows:
        old = prior.get(r["item_id"], {})
        merged.append({**r, **{k: old.get(k, "") for k in ("adjudicated_grade", "adjudicator", "adjudicated_at", "adjudication_notes")}})
    rv._write_csv(path, ADJUDICATION_COLUMNS, merged)
    return merged


def final_human_grades(ledger: Mapping[str, Mapping[str, Any]], adjudicated: Sequence[Mapping[str, str]] = ()) -> dict[str, int]:
    """``{item_id: final human grade}``: an adjudicated grade (with an adjudicator name) supersedes the first reviewer's grade."""
    final = {k: v["human_grade"] for k, v in ledger.items()}
    for a in adjudicated:
        g = rv.parse_human_grade(a.get("adjudicated_grade"))
        if g is None:
            continue
        if not (a.get("adjudicator") or "").strip():
            raise ReviewV2Error(f"{a['item_id']}: an adjudicated grade needs an adjudicator name")
        final[a["item_id"]] = g
    return final


# --------------------------------------------------------------------------- #
# Offline HTML
# --------------------------------------------------------------------------- #
def package_id(rows: Sequence[Mapping[str, Any]], label: str) -> str:
    h = hashlib.sha256((label + "|" + "\n".join(sorted(r["item_id"] for r in rows))).encode()).hexdigest()[:12]
    return f"{label}-{h}"


def _html_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    keep = ("item_id", "query_id", "query_text", "question_type", "chunk_id", "doc_id", "chunk_index", "chunk_text", "tier", "required",
            "ai_grade", "ai_rationale", "paper_title", "priority_score", "priority_reasons", "best_rank", "n_systems", "retrieved_by",
            "human_grade", "review_status", "notes", "reviewer", "reviewed_at")
    return [{k: r.get(k, "") for k in keep} for r in rows if r.get("tier") != "orphan"]


def render_review_html(rows: Sequence[Mapping[str, Any]], label: str, title: str) -> str:
    """One self-contained HTML file. All data is embedded; the page makes no network request."""
    payload = json.dumps({"package": package_id(rows, label), "title": title, "rows": _html_rows(rows),
                          "columns": list(EXPORT_COLUMNS)}, ensure_ascii=False)
    payload = payload.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return _HTML.replace("__PAYLOAD__", payload).replace("__TITLE__", _esc(title))


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
body{font:15px/1.5 system-ui,Segoe UI,sans-serif;margin:0;background:#f5f6f8;color:#1b1f24}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #d0d5dd;padding:8px 16px;z-index:5}
h1{font-size:16px;margin:0 0 4px}
.bar{height:8px;background:#e4e7ec;border-radius:4px;overflow:hidden}.bar i{display:block;height:100%;background:#2e7d32;width:0}
main{max-width:980px;margin:12px auto;padding:0 12px}
.card{background:#fff;border:1px solid #d0d5dd;border-radius:8px;padding:14px;margin-bottom:12px}
.q{font-size:17px;font-weight:600}.meta{color:#475467;font-size:13px}
pre{white-space:pre-wrap;word-wrap:break-word;background:#f9fafb;border:1px solid #e4e7ec;border-radius:6px;padding:10px;max-height:420px;overflow:auto;font:13.5px/1.45 Consolas,monospace}
button{font:inherit;border:1px solid #98a2b3;background:#fff;border-radius:6px;padding:5px 12px;cursor:pointer;margin:2px}
button.on{background:#1d4ed8;color:#fff;border-color:#1d4ed8}button.sel0.on{background:#b42318;border-color:#b42318}
button.sel3.on{background:#067647;border-color:#067647}button:disabled{opacity:.5}
textarea{width:100%;box-sizing:border-box;min-height:48px;font:inherit}
.hint{background:#fffbe6;border:1px solid #fde68a;padding:8px;border-radius:6px;font-size:13px}
.ai{background:#eef4ff;border:1px solid #c7d7fe;padding:8px;border-radius:6px;font-size:13px;margin-top:6px}
.tag{display:inline-block;background:#eef2f6;border-radius:10px;padding:1px 8px;font-size:12px;margin-right:4px}
label{margin-right:12px}input[type=text]{font:inherit;padding:3px 6px}
</style></head><body>
<header>
<h1>__TITLE__</h1>
<div class="meta" id="stats"></div><div class="bar"><i id="barfill"></i></div>
<div style="margin-top:6px">
 <label>Reviewer name <input type="text" id="reviewer" size="18" placeholder="required to export"></label>
 <label>Show <select id="filter"><option value="todo">to do</option><option value="p1">to do - first pass (priority)</option><option value="all">all</option><option value="unsure">unsure</option><option value="done">done</option></select></label>
 <label><input type="checkbox" id="reveal"> show AI grade and retrieval info</label>
 <button id="export">Export CSV</button>
 <button id="loadbtn">Load saved export…</button><input type="file" id="loadfile" accept=".csv" style="display:none">
</div></header>
<main>
<div class="hint" id="help"><b>How to review.</b> For each question read the passage and grade whether it helps answer THAT question:
<b>0</b> not relevant · <b>1</b> mentions the topic but does not answer · <b>2</b> relevant, contains part or most of the answer · <b>3</b> highly
relevant, answers (or is essential to) the question. For questions marked <i>unanswerable</i>, grade 2-3 only if the passage really
answers it. Use <b>Unsure</b> for ambiguous cases (they go to an adjudication queue). Keys: 0-3 grade · u unsure · s skip · n/→ next · p/← previous.
Your work saves automatically in this browser; use <b>Export CSV</b> regularly and keep the file. The AI grade and retrieval rank are hidden by
default so they do not bias you; tick the box to see them.</div>
<div id="list"></div><div id="pager" style="margin:8px 0"></div>
</main>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
(function(){
const D=JSON.parse(document.getElementById('payload').textContent);
const KEY='rag-review:'+D.package;
let st={}; try{st=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){st={}}
const rev=document.getElementById('reviewer'); rev.value=st.__reviewer||'';
rev.addEventListener('input',()=>{st.__reviewer=rev.value;save()});
function save(){try{localStorage.setItem(KEY,JSON.stringify(st))}catch(e){}}
D.rows.forEach(r=>{ if(r.review_status && r.review_status!=='pending' && !st[r.item_id]) st[r.item_id]={g:r.human_grade,s:r.review_status,n:r.notes||'',t:r.reviewed_at||'',r:r.reviewer||''}; });
function cur(r){return st[r.item_id]||{g:'',s:'pending',n:'',t:'',r:''}}
function done(r){return cur(r).s==='reviewed'}
function visible(){const f=document.getElementById('filter').value;
 return D.rows.filter(r=>{const s=cur(r).s;
  if(f==='all')return true; if(f==='todo')return s==='pending'||s==='skipped';
  if(f==='p1')return (s==='pending'||s==='skipped')&&Number(r.priority_score)>=7;
  if(f==='unsure')return s==='unsure'; return s==='reviewed';});}
let page=0;const PER=1;
function stats(){const n=D.rows.length,d=D.rows.filter(done).length,u=D.rows.filter(r=>cur(r).s==='unsure').length;
 document.getElementById('stats').textContent=d+' of '+n+' reviewed · '+u+' unsure · '+(n-d)+' remaining';
 document.getElementById('barfill').style.width=(100*d/n)+'%';}
function el(t,c,h){const e=document.createElement(t);if(c)e.className=c;if(h!==undefined)e.textContent=h;return e}
function render(){stats();const v=visible();const L=document.getElementById('list');L.innerHTML='';
 if(page>=v.length)page=Math.max(0,v.length-1);
 if(!v.length){L.appendChild(el('div','card','Nothing in this view.'));document.getElementById('pager').textContent='';return}
 const r=v[page],c=cur(r),reveal=document.getElementById('reveal').checked;
 const card=el('div','card');
 card.appendChild(el('div','meta','Item '+(page+1)+' of '+v.length+' in this view · '+r.query_id+' · '+r.question_type+(r.required==='yes'?' · required':'')));
 card.appendChild(el('div','q',r.query_text));
 const m=el('div','meta','Source paper: '+r.paper_title+' ('+r.doc_id+') · chunk '+r.chunk_index+' · tier '+r.tier);card.appendChild(m);
 const pre=el('pre','',r.chunk_text);card.appendChild(pre);
 const g=el('div');[0,1,2,3].forEach(k=>{const b=el('button','sel'+k+(String(c.g)===String(k)&&c.s==='reviewed'?' on':''),String(k));b.onclick=()=>setg(r,k);g.appendChild(b)});
 const bu=el('button',c.s==='unsure'?'on':'','Unsure');bu.onclick=()=>sets(r,'unsure');g.appendChild(bu);
 const bs=el('button',c.s==='skipped'?'on':'','Skip');bs.onclick=()=>sets(r,'skipped');g.appendChild(bs);
 const bc=el('button','','Clear');bc.onclick=()=>{delete st[r.item_id];save();render()};g.appendChild(bc);
 card.appendChild(g);
 const ta=el('textarea');ta.placeholder='Notes (optional)';ta.value=c.n||'';ta.oninput=()=>{const x=cur(r);st[r.item_id]=Object.assign({},x,{n:ta.value});save()};card.appendChild(ta);
 if(reveal){const a=el('div','ai');
  a.textContent='AI grade: '+(r.ai_grade===''?'(unjudged)':r.ai_grade)+(r.ai_rationale?' — '+r.ai_rationale:'')+' | best retrieval rank: '+(r.best_rank===''?'-':r.best_rank)+' | retrieved by '+r.n_systems+' system(s): '+r.retrieved_by+' | priority '+r.priority_score+' ['+r.priority_reasons+']';
  card.appendChild(a)}
 L.appendChild(card);
 const P=document.getElementById('pager');P.innerHTML='';
 const pb=el('button','','◀ Previous');pb.onclick=()=>{if(page>0){page--;render()}};const nb=el('button','','Next ▶');nb.onclick=()=>{if(page<v.length-1){page++;render()}};P.appendChild(pb);P.appendChild(nb);}
function stamp(){return new Date().toISOString()}
function setg(r,k){const x=cur(r);st[r.item_id]={g:String(k),s:'reviewed',n:x.n,t:stamp(),r:rev.value};save();autonext()}
function sets(r,s){const x=cur(r);st[r.item_id]={g:s==='unsure'?x.g:'',s:s,n:x.n,t:stamp(),r:rev.value};save();autonext()}
function autonext(){const f=document.getElementById('filter').value;if(f==='todo'||f==='p1'){render()}else{render()}}
function csv(v){v=String(v==null?'':v);return /[",\r\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v}
document.getElementById('export').onclick=()=>{
 if(!rev.value.trim()){alert('Enter your reviewer name first.');return}
 const lines=[D.columns.join(',')];
 D.rows.forEach(r=>{const c=cur(r);if(c.s==='pending')return;
  lines.push([r.item_id,r.query_id,r.chunk_id,c.g,c.s,c.r||rev.value,c.t,c.n].map(csv).join(','))});
 const blob=new Blob(['\ufeff'+lines.join('\r\n')+'\r\n'],{type:'text/csv'});const a=document.createElement('a');
 a.href=URL.createObjectURL(blob);a.download='review_export_'+D.package+'_'+new Date().toISOString().slice(0,10)+'.csv';a.click();};
document.getElementById('loadbtn').onclick=()=>document.getElementById('loadfile').click();
document.getElementById('loadfile').onchange=ev=>{const f=ev.target.files[0];if(!f)return;const rd=new FileReader();
 rd.onload=()=>{const rows=parseCsv(String(rd.result).replace(/^\ufeff/,''));const h=rows.shift()||[];const ix={};h.forEach((n,i)=>ix[n]=i);let n=0;
  rows.forEach(a=>{const id=a[ix.item_id];if(!id)return;st[id]={g:a[ix.human_grade]||'',s:a[ix.review_status]||'pending',n:a[ix.notes]||'',t:a[ix.reviewed_at]||'',r:a[ix.reviewer]||''};n++;});
  save();render();alert('Loaded '+n+' saved rows.');};rd.readAsText(f);};
function parseCsv(t){const out=[];let row=[],f='',q=false;for(let i=0;i<t.length;i++){const ch=t[i];
 if(q){if(ch==='"'){if(t[i+1]==='"'){f+='"';i++}else q=false}else f+=ch}
 else if(ch==='"')q=true;else if(ch===','){row.push(f);f=''}else if(ch==='\n'){row.push(f.replace(/\r$/,''));out.push(row);row=[];f=''}else f+=ch}
 if(f.length||row.length){row.push(f.replace(/\r$/,''));out.push(row)}return out.filter(r=>r.length>1||r[0])}
document.getElementById('filter').onchange=()=>{page=0;render()};
document.getElementById('reveal').onchange=render;
document.addEventListener('keydown',e=>{if(/TEXTAREA|INPUT|SELECT/.test((e.target.tagName||'')))return;const v=visible();const r=v[page];if(!r)return;
 if('0123'.includes(e.key)&&e.key!=='')setg(r,Number(e.key));else if(e.key==='u')sets(r,'unsure');else if(e.key==='s')sets(r,'skipped');
 else if(e.key==='n'||e.key==='ArrowRight'){if(page<v.length-1){page++;render()}}else if(e.key==='p'||e.key==='ArrowLeft'){if(page>0){page--;render()}}});
render();
})();
</script></body></html>
"""
