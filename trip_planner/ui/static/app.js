"use strict";
const $ = id => document.getElementById(id);
const token = document.querySelector('meta[name="trip-session"]').content;
const chat = $("conversation");
const welcome = $("welcome");
const initialWelcome = welcome.cloneNode(true);
let busy = false, timer = null;

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function scrollEnd() { chat.scrollTop = chat.scrollHeight; }
async function api(path, payload) {
  const res = await fetch(path, {
    method: payload === undefined ? "GET" : "POST",
    headers: {"X-Trip-Session": token, "Content-Type": "application/json"},
    cache: "no-store",
    ...(payload === undefined ? {} : {body: JSON.stringify(payload)})
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The local planner could not complete the request.");
  return data;
}
// Render only a small Markdown subset using text nodes; no provider HTML,
// scripts, remote images or unsafe protocols are ever interpreted.
function inline(node, value) {
  const tokens = /\*\*([^*\n]+)\*\*|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>]+)/g;
  let start = 0;
  for (const match of value.matchAll(tokens)) {
    node.append(document.createTextNode(value.slice(start, match.index)));
    if (match[1]) node.append(el("strong", match[1]));
    else {
      const raw = match[3] || match[4];
      const url = raw.replace(/[.,;!?]+$/, "");
      try {
        const parsed = new URL(url);
        if (!["http:", "https:"].includes(parsed.protocol)) throw Error();
        const a = el("a", match[2] || url);
        a.href = parsed.href; a.target = "_blank"; a.rel = "noopener noreferrer";
        node.append(a);
        if (url !== raw) node.append(document.createTextNode(raw.slice(url.length)));
      } catch (_) { node.append(document.createTextNode(match[0])); }
    }
    start = match.index + match[0].length;
  }
  node.append(document.createTextNode(value.slice(start)));
}
function rich(node, value) {
  const lines = String(value).split(/\r?\n/);
  let list = null;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i], clean = line.trim();
    if (!clean) { list = null; continue; }
    const heading = clean.match(/^(#{1,6})\s+(.*)$/);
    const bullet = clean.match(/^[-*]\s+(.*)$/);
    const numbered = clean.match(/^\d+[.)]\s+(.*)$/);
    if (clean.includes("|") && i+1 < lines.length && /^\s*\|?[\s:\-|]+\|?\s*$/.test(lines[i+1]) && lines[i+1].includes("-")) {
      const wrap = el("div",undefined,"table-wrap"), table = el("table");
      const cells = str => str.trim().replace(/^\||\|$/g,"").split("|").map(v => v.trim());
      let tr = el("tr");
      for (const cell of cells(clean)) { const th = el("th"); inline(th,cell); tr.append(th); }
      const thead=el("thead"); thead.append(tr); table.append(thead);
      const tbody=el("tbody");
      i += 2;
      while (i < lines.length && lines[i].includes("|")) {
        tr=el("tr");
        for (const cell of cells(lines[i])) { const td=el("td"); inline(td,cell); tr.append(td); }
        tbody.append(tr); i++;
      }
      i--; table.append(tbody); wrap.append(table); node.append(wrap); list=null; continue;
    }
    if (bullet || numbered) {
      const tag = bullet ? "UL" : "OL";
      if (!list || list.tagName !== tag) { list = el(tag.toLowerCase()); node.append(list); }
      const li = el("li"); inline(li,(bullet || numbered)[1]); list.append(li); continue;
    }
    list = null;
    const block = heading ? el("h" + Math.max(2, Math.min(4,heading[1].length))) : el("p");
    if (/^\*\*(?:Bottom line|My pick|My advice):\*\*/i.test(clean)) block.classList.add("advisor-takeaway");
    inline(block, heading ? heading[2] : line); node.append(block);
  }
}
function appendSources(bubble, sources) {
  if (!Array.isArray(sources) || !sources.length) return;
  const details = el("details", undefined, "answer-sources");
  details.append(el("summary", "Supporting research"));
  const list = el("ul");
  for (const source of sources) {
    try {
      const url = new URL(source.url);
      if (!["http:", "https:"].includes(url.protocol) || url.username || url.password) continue;
      const a = el("a", source.title || url.hostname);
      a.href = url.href; a.target = "_blank"; a.rel = "noopener noreferrer";
      const li = el("li"); li.append(a); list.append(li);
    } catch (_) {}
  }
  if (list.childElementCount) {
    details.append(el("p", "Related research; verify individual claims where important.", "subtle"), list);
    bubble.append(details);
  }
}
function appendMessage(role, message, meta, sources) {
  $("welcome")?.remove();
  const turn = el("article",undefined,"turn "+role);
  if (role === "assistant") turn.append(el("div","✳","avatar"));
  const bubble=el("div",undefined,"bubble");
  if (role==="assistant") rich(bubble,message); else bubble.textContent=message;
  if (role === "assistant") appendSources(bubble, sources);
  if (meta) bubble.append(el("div",meta,"turn-meta"));
  turn.append(bubble); chat.append(turn); scrollEnd(); return bubble;
}
function row(dl,label,value) {
  if (value === null || value === undefined || value === "" || (Array.isArray(value) && !value.length)) return;
  const item=el("div"); item.append(el("dt",label),el("dd",Array.isArray(value)?value.join(", "):value)); dl.append(item);
}
function showState(data) {
  const c=data.context || {}, g=c.travellers || {}, prefs=c.preferences || {}, constraints=c.constraints || {};
  const dl=$("context"); dl.replaceChildren();
  const place=(city,country)=> city ? (country && !city.toLowerCase().includes(country.toLowerCase()) ? city+", "+country : city) : country;
  row(dl,"Origin",place(c.origin,c.origin_country)||"Not set");
  row(dl,"Destination",place(c.destination,c.destination_country)||"Not set");
  row(dl,"Scope",c.travel_scope);
  row(dl,"Duration",c.duration_days ? c.duration_days+" days" : null);
  row(dl,"Dates",[c.start_date,c.return_date].filter(Boolean).join(" → ")||c.travel_window);
  row(dl,"Travellers",c.party_size ? c.party_size+" total" : null);
  row(dl,"Adults",g.adults); row(dl,"Children",g.children_count); row(dl,"Child ages",g.children_ages);
  row(dl,"Max drive",c.max_drive_hours ? c.max_drive_hours+" h":null);
  row(dl,"Max flight",constraints.max_flight_hours ? constraints.max_flight_hours+" h":null);
  row(dl,"Flights",constraints.direct_flights_only?"Nonstop only":null);
  row(dl,"Budget",constraints.total_budget ? constraints.total_budget.amount+" "+constraints.total_budget.currency:null);
  row(dl,"Exclude",constraints.excluded_countries);
  row(dl,"Activities",prefs.preferred_activities); row(dl,"Dietary",prefs.dietary_preferences);
  row(dl,"Passports",c.passport_nationalities); row(dl,"Residence",c.residence_status || c.residence_country);
  row(dl,"Base",c.base_city); row(dl,"Places",c.places_of_interest);
  row(dl,"Mobility",c.mobility_preferences); row(dl,"Stay preferences",c.accommodation_preferences);
  const pending=$("pending"); pending.replaceChildren();
  for (const item of data.pending||[]) pending.append(el("p","Waiting for: "+item.field.replaceAll("_"," "),"pending"));
  const b=data.budget || {}, calls=b.calls||{}, budget=$("budget"); budget.replaceChildren();
  row(budget,"Maps",(calls.places||0)+(calls.route||0)+(calls.matrix||0)+" / "+(b.maps_limit||0));
  row(budget,"Flights",(calls.flights||0)+" / "+(b.flight_limit||0));
  if (b.flight_limit) row(budget,"Est. flight credits",b.estimated_flight_credits||0);
  const models=$("models"); models.replaceChildren();
  for (const [key,val] of Object.entries(data.models||{})) row(models,key,val);
}
function showDiagnostics(data) {
  const metrics=data.metrics||[], d=$("diagnostics"); d.replaceChildren();
  const turn=metrics.find(m=>m.stage==="turn");
  const tokens=metrics.reduce((sum,m)=>sum+(m.token_usage?.total_tokens||0),0);
  const dl=el("dl",undefined,"facts compact");
  row(dl,"Actions",(data.actions||[]).join(", ")||"None");
  row(dl,"Elapsed",turn ? turn.elapsed_seconds.toFixed(1)+" s":null);
  row(dl,"Reported tokens",tokens);
  for (const m of metrics) {
    if (m.research_contract_status) row(dl,m.stage.replaceAll("_"," "),m.research_contract_status);
  }
  d.append(dl,el("pre",JSON.stringify({routing:data.routing,metrics},null,2)));
}
function setBusy(value) {
  busy=value;
  for (const id of ["send","reset","message"]) $(id).disabled=value;
  document.querySelectorAll(".suggestion").forEach(b=>b.disabled=value);
  if ($("evaluation-consent")) $("evaluation-consent").disabled=value;
  $("progress").hidden=!value;
  clearInterval(timer);
  if (value) {
    const start=Date.now();
    const update=()=>{$("progress-label").textContent="Working on your request… "+Math.floor((Date.now()-start)/1000)+"s";};
    update(); timer=setInterval(update,1000);
  }
}
function appendEvaluation(bubble, evaluation) {
  if (!evaluation) return;
  if (evaluation.status !== "recorded") {
    bubble.append(el("p", "Quality review record could not be saved.", "subtle"));
    return;
  }
  const box = el("div", undefined, "evaluation-feedback");
  const status = el("span", "Saved for quality review", "subtle");
  box.append(status);
  const buttons = [];
  for (const [label, rating] of [["Helpful", "helpful"], ["Needs improvement", "needs_improvement"]]) {
    const b = el("button", label, "secondary"); b.type = "button";
    buttons.push(b);
    b.addEventListener("click", async () => {
      buttons.forEach(x => x.disabled = true);
      try {
        await api("/api/evaluation/feedback", {record_id: evaluation.record_id, rating});
        status.textContent = "Feedback saved";
      } catch (_) {
        status.textContent = "Feedback unavailable";
        buttons.forEach(x => x.disabled = false);
      }
    });
    box.append(b);
  }
  bubble.append(box);
}
async function send(message) {
  message=message.trim();
  if (busy||!message) return;
  const consent = $("evaluation-consent");
  const payload = consent ? {message, record_evaluation: consent.checked} : {message};
  $("message").value="";
  appendMessage("user",message); setBusy(true);
  try {
    const result=await api("/api/chat",payload);
    const turn=(result.metrics||[]).find(m=>m.stage==="turn");
    const bubble = appendMessage("assistant",result.reply,turn ? (result.actions.join(", ")||"Concierge")+" · "+turn.elapsed_seconds.toFixed(1)+"s":null, result.sources);
    appendEvaluation(bubble, result.evaluation);
    showState(result); showDiagnostics(result);
  } catch (error) {
    appendMessage("assistant",error.message).classList.add("error-message");
    // A failed request may have consumed provider budget; refresh counters,
    // but never automatically retry the message or a paid lookup.
    try { showState(await api("/api/state")); } catch (_) {}
  } finally { setBusy(false); $("message").focus(); scrollEnd(); }
}
$("compose").addEventListener("submit",e=>{e.preventDefault();send($("message").value);});
$("message").addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();send(e.target.value);}});
chat.addEventListener("click",e=>{const b=e.target.closest(".suggestion");if(b&&!busy){$("message").value=b.dataset.prompt;$("message").focus();}});
$("reset").addEventListener("click",async()=>{
  if(busy)return;
  if(!confirm("Start a new trip? Current conversation details will be cleared. Lookup limits and any consented quality-review records remain unchanged."))return;
  setBusy(true);
  try { const data=await api("/api/reset",{});chat.replaceChildren(initialWelcome.cloneNode(true));showState(data);
    $("diagnostics").replaceChildren(el("p","Send a message to see routing and tool usage.","subtle")); $("message").value=""; if ($("evaluation-consent")) $("evaluation-consent").checked=false; }
  catch(error){appendMessage("assistant",error.message).classList.add("error-message");}
  finally{setBusy(false);}
});
api("/api/state").then(data=>{showState(data); if(data.context?.origin||data.context?.destination) {
  const sub=$("welcome")?.querySelector("p");if(sub)sub.textContent="Your existing trip details are still active. Continue the conversation, or start a new trip. Previous messages are not restored when the page reloads.";
}}).catch(error=>appendMessage("assistant",error.message).classList.add("error-message"));