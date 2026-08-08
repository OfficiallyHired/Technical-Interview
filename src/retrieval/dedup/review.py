from __future__ import annotations

from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from retrieval.dedup.catalog import CatalogError
from retrieval.dedup.models import Decision, QuestionRecord
from retrieval.dedup.normalization import differing_tokens
from retrieval.dedup.workflow import DedupService


class DecisionPayload(BaseModel):
    decision: Decision
    preferred_id: str | None = None


class ClusterPayload(BaseModel):
    canonical_id: str


def _quality_score(record: QuestionRecord) -> float:
    chars = max(len(record.answer), 1)
    answer_length = min(chars / 400.0, 1.0) * min(2_500.0 / chars, 1.0)
    topic_scores = record.raw.get("topic_scores") or {}
    topic_confidence = float(topic_scores.get(record.primary_topic, 0.0))
    question_form = float(record.question.rstrip().endswith("?"))
    extraction_integrity = float(not bool(record.raw.get("code_removed")))
    return (
        0.50 * answer_length
        + 0.25 * topic_confidence
        + 0.15 * question_form
        + 0.10 * extraction_integrity
    )


def _record_payload(record: QuestionRecord) -> dict[str, object]:
    return {
        "id": record.id,
        "question": record.question,
        "answer": record.answer,
        "primary_topic": record.primary_topic,
        "topics": record.topics,
        "ancestors": record.ancestors,
        "seniority": record.raw.get("seniority") or [],
        "source_url": record.source_url,
        "source_title": record.raw.get("source_title"),
        "answer_chars": record.raw.get("answer_chars", len(record.answer)),
        "code_removed": bool(record.raw.get("code_removed")),
        "has_table": bool(record.raw.get("has_table")),
        "state": record.state,
        "batch_id": record.batch_id,
        "quality_score": round(_quality_score(record), 4),
    }


def create_review_app(
    service: DedupService,
    *,
    default_batch: str | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Question-bank duplicate review",
        docs_url="/docs",
        redoc_url=None,
    )
    app.state.default_batch = default_batch

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def review_page() -> str:
        return REVIEW_HTML

    @app.get("/api/batches")
    def batches() -> list[dict[str, object]]:
        return [dict(row) for row in service.catalog.list_batches()]

    @app.get("/api/config")
    def config() -> dict[str, str | None]:
        return {"default_batch": app.state.default_batch}

    @app.get("/api/progress/{batch_id}")
    def progress(
        batch_id: str,
        queue: Literal["review", "calibration"] = "review",
    ) -> dict[str, int]:
        try:
            service.catalog.get_batch(batch_id)
            return service.catalog.progress(batch_id, queue=queue)
        except CatalogError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/pairs/{batch_id}")
    def pairs(
        batch_id: str,
        queue: Literal["review", "calibration", "raw"] = "review",
        decision: Literal[
            "all", "pending", "duplicate", "related", "distinct", "unsure"
        ] = "pending",
        filter_mode: Literal["and", "or"] = "and",
        min_question_cosine: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
        min_answer_cosine: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
        min_question_lexical: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
        min_answer_lexical: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=100)] = 1,
    ) -> dict[str, object]:
        clauses = ["p.batch_id = ?"]
        params: list[object] = [batch_id]
        if queue != "raw":
            clauses.append(f"p.{queue} = 1")
        thresholds = [
            ("p.question_cosine >= ?", min_question_cosine),
            ("p.answer_cosine >= ?", min_answer_cosine),
            ("p.question_lexical_similarity >= ?", min_question_lexical),
            ("p.answer_lexical_similarity >= ?", min_answer_lexical),
        ]
        active_thresholds = [
            (clause, value) for clause, value in thresholds if value is not None
        ]
        if active_thresholds:
            operator = " AND " if filter_mode == "and" else " OR "
            clauses.append(
                "(" + operator.join(clause for clause, _ in active_thresholds) + ")"
            )
            params.extend(value for _, value in active_thresholds)
        if decision == "pending":
            clauses.append("d.pair_id IS NULL")
        elif decision != "all":
            clauses.append("d.decision = ?")
            params.append(decision)
        count_row = service.catalog.connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM candidate_pairs AS p
            LEFT JOIN decisions AS d ON d.pair_id = p.pair_id
            WHERE
            """
            + " AND ".join(clauses),
            params,
        ).fetchone()
        rows = service.catalog.connection.execute(
            """
            SELECT p.*, d.decision, d.preferred_id, d.updated_at
            FROM candidate_pairs AS p
            LEFT JOIN decisions AS d ON d.pair_id = p.pair_id
            WHERE
            """
            + " AND ".join(clauses)
            + " ORDER BY COALESCE(p.rank, 2147483647), p.score DESC, p.pair_id "
            "LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()
        items: list[dict[str, object]] = []
        for row in rows:
            pair = service.catalog._candidate_from_row(row)
            records = service.catalog.records_by_ids([pair.left_id, pair.right_id])
            left = records[pair.left_id]
            right = records[pair.right_id]
            left_only, right_only = differing_tokens(left.question, right.question)
            recommendation = (
                left.id if _quality_score(left) >= _quality_score(right) else right.id
            )
            items.append(
                {
                    "pair": pair.asdict(),
                    "decision": row["decision"],
                    "preferred_id": row["preferred_id"],
                    "updated_at": row["updated_at"],
                    "left": _record_payload(left),
                    "right": _record_payload(right),
                    "left_only_tokens": left_only,
                    "right_only_tokens": right_only,
                    "recommended_id": recommendation,
                }
            )
        return {
            "total": int(count_row["count"]),
            "offset": offset,
            "items": items,
        }

    @app.put("/api/pair/{pair_id_value}")
    def save_pair(pair_id_value: str, payload: DecisionPayload) -> dict[str, str]:
        try:
            service.catalog.save_decision(
                pair_id_value, payload.decision, payload.preferred_id
            )
        except CatalogError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "saved"}

    @app.delete("/api/pair/{pair_id_value}")
    def delete_pair(pair_id_value: str) -> dict[str, str]:
        service.catalog.delete_decision(pair_id_value)
        return {"status": "deleted"}

    @app.get("/api/clusters/{batch_id}")
    def clusters(batch_id: str) -> list[dict[str, object]]:
        result = service.review_clusters(batch_id)
        for cluster in result:
            records = service.catalog.records_by_ids(cluster["members"])
            cluster["records"] = [
                _record_payload(records[record_id]) for record_id in cluster["members"]
            ]
        return result

    @app.put("/api/cluster/{batch_id}/{cluster_id}")
    def choose_cluster(
        batch_id: str, cluster_id: str, payload: ClusterPayload
    ) -> dict[str, str]:
        try:
            service.choose_cluster(batch_id, cluster_id, payload.canonical_id)
        except CatalogError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "saved"}

    return app


REVIEW_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Duplicate question review</title>
  <style>
    :root { color-scheme: dark; --bg:#10151d; --panel:#18212d; --line:#2c3c50;
      --text:#edf3f8; --muted:#9eb0c2; --accent:#65b7ff; --good:#58d68d;
      --warn:#f5b041; --bad:#ec7063; }
    * { box-sizing:border-box; }
    body { margin:0; background:var(--bg); color:var(--text);
      font:14px/1.5 system-ui, sans-serif; }
    header { position:sticky; top:0; z-index:2; background:#111a24;
      border-bottom:1px solid var(--line); padding:12px 20px; display:flex;
      gap:12px; align-items:center; flex-wrap:wrap; }
    select,button,input { color:var(--text); background:#223044; border:1px solid #40536a;
      border-radius:7px; padding:8px 11px; }
    input { width:92px; }
    button { cursor:pointer; } button:hover { border-color:var(--accent); }
    .progress { margin-left:auto; color:var(--muted); }
    main { max-width:1500px; margin:auto; padding:20px; }
    .signals { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:14px; }
    .filters { width:100%; max-width:1500px; margin:4px auto 0; display:flex;
      gap:10px; align-items:end; flex-wrap:wrap; padding:0 0 4px; }
    .filters label { display:flex; flex-direction:column; gap:3px;
      color:var(--muted); font-size:12px; }
    .pill { padding:5px 8px; border-radius:999px; background:#223044; color:#cdd9e5; }
    .grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
    article { background:var(--panel); border:1px solid var(--line); border-radius:10px;
      padding:18px; min-width:0; }
    h2 { font-size:18px; line-height:1.35; margin:0 0 12px; }
    .meta,.tokens { color:var(--muted); font-size:13px; overflow-wrap:anywhere; }
    .answer { white-space:pre-wrap; max-height:360px; overflow:auto; margin-top:15px;
      border-top:1px solid var(--line); padding-top:15px; }
    .actions { display:flex; justify-content:center; flex-wrap:wrap; gap:10px;
      padding:20px 0; }
    .duplicate { border-color:var(--good); } .related { border-color:var(--warn); }
    .distinct { border-color:var(--bad); }
    .empty { text-align:center; color:var(--muted); padding:80px 20px; }
    a { color:var(--accent); } .recommended { color:var(--good); font-weight:600; }
    @media(max-width:850px){ .grid{grid-template-columns:1fr}
      .progress{margin-left:0;width:100%} }
  </style>
</head>
<body>
<header>
  <strong>Duplicate review</strong>
  <select id="batch"></select>
  <select id="queue"><option value="calibration">Calibration</option>
    <option value="review">Main review</option>
    <option value="raw">Raw candidates</option></select>
  <select id="filter"><option value="pending">Pending</option>
    <option value="all">All</option><option value="duplicate">Duplicate</option>
    <option value="related">Related</option><option value="distinct">Distinct</option>
    <option value="unsure">Unsure</option></select>
  <button id="clusters">Resolve clusters</button>
  <button id="previous">Previous</button><button id="next">Next</button>
  <span class="progress" id="progress"></span>
  <div class="filters">
    <label>Combine filters
      <select id="filterMode"><option value="and">AND</option>
        <option value="or">OR</option></select>
    </label>
    <label>Min question cosine
      <input id="minQuestionCosine" type="number" min="0" max="1" step="0.01"
        placeholder="disabled">
    </label>
    <label>Min answer cosine
      <input id="minAnswerCosine" type="number" min="0" max="1" step="0.01"
        placeholder="disabled">
    </label>
    <label>Min question lexical
      <input id="minQuestionLexical" type="number" min="0" max="1" step="0.01"
        placeholder="disabled">
    </label>
    <label>Min answer lexical
      <input id="minAnswerLexical" type="number" min="0" max="1" step="0.01"
        placeholder="disabled">
    </label>
    <button id="applyFilters">Apply thresholds</button>
    <span class="meta">Blank threshold = disabled; use values from 0 to 1.</span>
  </div>
</header>
<main>
  <p class="meta">Calibration is a sample, not a queue you must finish. Once you
    have at least 20 duplicate and 20 nonduplicate labels, run
    <code>uv run python -m retrieval.dedup calibrate</code>. The main review then
    contains only classifier-positive and exact-collision pairs.</p>
  <div id="content" class="empty">Loading…</div>
</main>
<script>
const state={offset:0,total:0,item:null,mode:"pairs"};
const $=id=>document.getElementById(id);
const thresholdControlIds=["filterMode","minQuestionCosine","minAnswerCosine",
  "minQuestionLexical","minAnswerLexical","applyFilters"];
const esc=v=>String(v??"");
const html=v=>esc(v).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
async function json(url,options){const response=await fetch(url,options);
  if(!response.ok){const body=await response.json().catch(()=>({detail:response.statusText}));
    throw new Error(body.detail||response.statusText)} return response.json()}
async function loadBatches(defaultBatch){const rows=await json("/api/batches"); $("batch").innerHTML="";
  for(const row of rows){const o=document.createElement("option");o.value=row.batch_id;
    o.textContent=`${row.batch_id} — ${row.state} (${row.record_count})`;
    if(row.batch_id===defaultBatch)o.selected=true;
    else if(!defaultBatch&&row.state!=="committed"&&!$("batch").value)o.selected=true;
    $("batch").append(o)}}
function recordCard(record,side,tokens,recommended){
  const article=document.createElement("article");
  const title=document.createElement("h2");title.textContent=record.question;article.append(title);
  const meta=document.createElement("div");meta.className="meta";
  const validUrl=record.source_url&&/^https?:\/\//i.test(record.source_url);
  const source=validUrl?`<a target="_blank" rel="noreferrer" href="${html(record.source_url)}">${html(record.source_title||record.source_url)}</a>`:"No source";
  meta.innerHTML=`<div>${source}</div><div>Topics: ${html(record.topics.join(", ")||"none")}</div>
    <div>Seniority: ${html(record.seniority.join(", ")||"none")} · Answer chars: ${record.answer_chars}</div>
    <div>Quality: ${record.quality_score} ${record.id===recommended?'<span class="recommended">· recommended canonical</span>':""}</div>`;
  article.append(meta);const diff=document.createElement("div");diff.className="tokens";
  diff.textContent=`Only on ${side}: ${tokens.join(", ")||"—"}`;article.append(diff);
  const answer=document.createElement("div");answer.className="answer";answer.textContent=record.answer;
  article.append(answer);return article}
async function load(){
  if(state.mode==="clusters"){await loadClusters();return}
  const batch=$("batch").value,queue=$("queue").value,filter=$("filter").value;
  if(!batch)return;
  const params=new URLSearchParams({queue,decision:filter,offset:state.offset,limit:1});
  const thresholdInputs={
    min_question_cosine:"minQuestionCosine",min_answer_cosine:"minAnswerCosine",
    min_question_lexical:"minQuestionLexical",min_answer_lexical:"minAnswerLexical"};
  if(queue==="raw"){
    params.set("filter_mode",$("filterMode").value);
    for(const [parameter,id] of Object.entries(thresholdInputs)){
      const value=$(id).value.trim();if(value!=="")params.set(parameter,value)}
  }
  const data=await json(`/api/pairs/${batch}?${params}`);
  state.total=data.total;state.item=data.items[0]||null;
  if(queue==="raw"){
    $("progress").textContent=`${Math.min(state.offset+1,state.total)} / ${state.total} filtered raw pairs`;
  }else{
    const progress=await json(`/api/progress/${batch}?queue=${queue}`);
    $("progress").textContent=`${Math.min(state.offset+1,state.total)} / ${state.total} · ${progress.resolved} resolved · ${progress.pending} pending · ${progress.unsure} unsure`;
  }
  const root=$("content");root.innerHTML="";
  if(!state.item){root.className="empty";root.textContent="No pairs in this view.";return}
  root.className="";const item=state.item,p=item.pair;
  const signals=document.createElement("div");signals.className="signals";
  const values={scope:p.scope,score:p.score,probability:p.probability,
    "classifier version":p.classifier_version,
    "question cosine":p.question_cosine,"answer cosine":p.answer_cosine,
    "question lexical":p.question_lexical_similarity,
    "answer lexical":p.answer_lexical_similarity,"token Jaccard":p.token_jaccard,
    "topic Jaccard":p.topic_jaccard,forced:p.forced_reason||"no"};
  for(const [key,value] of Object.entries(values)){const span=document.createElement("span");
    span.className="pill";span.textContent=`${key}: ${value??"—"}`;signals.append(span)}root.append(signals);
  const grid=document.createElement("div");grid.className="grid";
  grid.append(recordCard(item.left,"left",item.left_only_tokens,item.recommended_id));
  grid.append(recordCard(item.right,"right",item.right_only_tokens,item.recommended_id));root.append(grid);
  const actions=document.createElement("div");actions.className="actions";
  const specs=[["Duplicate — keep left (1)","duplicate",item.left.id,"duplicate"],
    ["Duplicate — keep right (2)","duplicate",item.right.id,"duplicate"],
    ["Related (R)","related",null,"related"],["Distinct (N)","distinct",null,"distinct"],
    ["Unsure (U)","unsure",null,""],["Undo (Z)","undo",null,""]];
  for(const [label,decision,preferred,klass] of specs){const b=document.createElement("button");
    b.textContent=label;b.className=klass;b.onclick=()=>decide(decision,preferred);actions.append(b)}root.append(actions)}
async function decide(decision,preferred){
  if(!state.item)return;const id=state.item.pair.pair_id;
  if(decision==="undo")await json(`/api/pair/${id}`,{method:"DELETE"});
  else await json(`/api/pair/${id}`,{method:"PUT",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({decision,preferred_id:preferred})});
  if($("filter").value!=="pending")state.offset=Math.min(state.offset+1,Math.max(state.total-1,0));
  await load()}
async function loadClusters(){
  const batch=$("batch").value;if(!batch)return;
  const clusters=await json(`/api/clusters/${batch}`),root=$("content");root.innerHTML="";
  const unresolved=clusters.filter(cluster=>cluster.needs_choice);
  $("progress").textContent=`${clusters.length} duplicate clusters · ${unresolved.length} need a canonical choice`;
  if(!clusters.length){root.className="empty";root.textContent="No confirmed duplicate clusters yet.";return}
  root.className="";
  for(const cluster of clusters){const section=document.createElement("article");section.style.marginBottom="16px";
    const heading=document.createElement("h2");heading.textContent=`Cluster ${cluster.cluster_id}${cluster.needs_choice?" — choice required":""}`;section.append(heading);
    for(const record of cluster.records){const row=document.createElement("div");row.style.cssText="padding:10px 0;border-top:1px solid var(--line)";
      const question=document.createElement("div");question.textContent=record.question;row.append(question);
      const button=document.createElement("button");button.textContent=record.id===cluster.canonical_id?"Canonical ✓":"Choose canonical";
      button.style.marginTop="6px";button.onclick=async()=>{await json(`/api/cluster/${batch}/${cluster.cluster_id}`,{method:"PUT",headers:{"Content-Type":"application/json"},body:JSON.stringify({canonical_id:record.id})});await loadClusters()};
      row.append(button);section.append(row)}root.append(section)}}
$("clusters").onclick=()=>{state.mode=state.mode==="pairs"?"clusters":"pairs";$("clusters").textContent=state.mode==="pairs"?"Resolve clusters":"Back to pairs";load()};
$("previous").onclick=()=>{state.offset=Math.max(0,state.offset-1);load()};
$("next").onclick=()=>{state.offset=Math.min(Math.max(state.total-1,0),state.offset+1);load()};
for(const id of ["batch","filter"])$(id).onchange=()=>{state.offset=0;load()};
function updateThresholdControls(){
  const disabled=$("queue").value!=="raw";
  for(const id of thresholdControlIds)$(id).disabled=disabled}
$("queue").onchange=()=>{
  if($("queue").value==="raw"&&$("minQuestionCosine").value===""){
    $("minQuestionCosine").value="0.80"}
  updateThresholdControls();
  state.offset=0;load()};
$("applyFilters").onclick=()=>{state.offset=0;state.mode="pairs";load()};
document.addEventListener("keydown",event=>{if(event.target.matches("select,input,textarea"))return;
  const item=state.item;if(!item)return;
  if(event.key==="1")decide("duplicate",item.left.id);
  else if(event.key==="2")decide("duplicate",item.right.id);
  else if(event.key.toLowerCase()==="r")decide("related",null);
  else if(event.key.toLowerCase()==="n")decide("distinct",null);
  else if(event.key.toLowerCase()==="u")decide("unsure",null);
  else if(event.key.toLowerCase()==="z")decide("undo",null)});
(async()=>{try{const config=await json("/api/config");
  await loadBatches(config.default_batch);updateThresholdControls();await load()}
  catch(error){$("content").textContent=error.message}})();
</script>
</body>
</html>"""
