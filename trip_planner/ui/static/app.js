"use strict";
const $ = id => document.getElementById(id);
let token = document.querySelector('meta[name="trip-session"]').content;
const chat = $("conversation");
const welcome = $("welcome");
const initialWelcome = welcome.cloneNode(true);
let busy = false, timer = null, hostedSessionActive = null;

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
  if (!res.ok) {
    const error = new Error(typeof data.detail === "string" ? data.detail : "The local planner could not complete the request.");
    error.code = typeof data.code === "string" ? data.code : "";
    throw error;
  }
  return data;
}
// Recover only a rejected preflight. GET the existing authenticated root to
// renew the cookie/token if needed, but never replay a chat or other POST.
function sessionRecoveryNeeded(error) {
  return ["session_refresh_required","session_expired"].includes(error?.code);
}
async function refreshHostedSession() {
  const res = await fetch("/", {method:"GET", cache:"no-store", credentials:"same-origin"});
  if (!res.ok) throw new Error("Session refresh failed.");
  const page = new DOMParser().parseFromString(await res.text(), "text/html");
  const renewed = page.querySelector('meta[name="trip-session"]')?.content;
  if (!renewed || !/^[a-f0-9]{64}$/.test(renewed)) throw new Error("Session refresh failed.");
  token = renewed;
  const state = await api("/api/state");
  if (typeof state.session_active !== "boolean") throw new Error("Session refresh failed.");
  // Do not copy old displayed chat or consent across an expired/replaced
  // session. The new authenticated state is authoritative.
  chat.replaceChildren(initialWelcome.cloneNode(true));
  showState(state);
  $("diagnostics").replaceChildren(el("p","Send a message to see routing and tool usage.","subtle"));
  if ($("evaluation-consent")) $("evaluation-consent").checked=false;
  return state.session_active;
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
// Rich views are an enhancement of the canonical reply, not a second
// answer. Match every byte of the table before replacing it with a visual.
// No raw HTML or background photo requests. External photos require a click.
function canonicalTable(table) {
  const safe = cell => typeof cell === "string" && cell.length > 0 && cell.length <= 2400 && !/[|\r\n]/.test(cell);
  if (!table || !Array.isArray(table.columns) || table.columns.length < 2 || table.columns.length > 3 ||
      !table.columns.every(safe) || !Array.isArray(table.rows) || table.rows.length < 2 || table.rows.length > 14 ||
      !table.rows.every(row => Array.isArray(row) && row.length === table.columns.length && row.every(safe))) return null;
  const line = cells => "| " + cells.join(" | ") + " |";
  return [line(table.columns), line(table.columns.map(() => "---")), ...table.rows.map(line)].join("\n");
}
function visualMatch(presentation, block, wholeReply) {
  if (presentation?.version !== 1 || !Array.isArray(presentation.tables) || presentation.tables.length > 4) return null;
  const matches = presentation.tables.map((table,index)=>({table,index})).filter(x=>canonicalTable(x.table) === block);
  if (matches.length !== 1 || wholeReply.split(block).length !== 2) return null;
  return matches[0];
}
function safeActionLink(link) {
  if (typeof link?.url !== "string" || link.url.length > 2048) return null;
  let url;
  try { url = new URL(link.url); } catch (_) { return null; }
  if (url.protocol !== "https:" || url.username || url.password || url.port) return null;
  const lower = url.hostname.toLowerCase();
  if (link.kind === "map_search" || link.kind === "directions") {
    const search = link.kind === "map_search";
    if (lower !== "www.google.com" || url.pathname !== (search ? "/maps/search/" : "/maps/dir/") ||
        url.hash || url.searchParams.get("api") !== "1" || url.searchParams.getAll("api").length!==1 ||
        !url.searchParams.get(search ? "query" : "destination") ||
        url.searchParams.getAll(search ? "query" : "destination").length!==1 ||
        [...url.searchParams.keys()].some(k=>!["api",search?"query":"destination"].includes(k))) return null;
  } else if (link.kind === "related_page") {
    if (!lower.includes(".") || /(?:^|\.)(localhost|local|internal)$/.test(lower) ||
        /^[0-9.]+$/.test(lower) || lower.startsWith("[") ||
        [...url.searchParams.keys()].some(k=>/token|password|secret|credential|api.?key|signature|session|auth/i.test(k))) return null;
  } else return null;
  return url;
}
function appendPlaceLinks(node, group) {
  if (!group || !Array.isArray(group.links) || group.links.length > 3) return false;
  const links = el("div",undefined,"place-links");
  const labels = {map_search:"Map search", directions:"Directions", related_page:"Related page"};
  const used = new Set();
  for (const link of group.links) {
    const url = safeActionLink(link);
    if (!url || used.has(link.kind)) continue;
    used.add(link.kind);
    const label = labels[link.kind];
    const a = el("a",label,"place-link");
    a.href=url.href; a.target="_blank"; a.rel="noopener noreferrer";
    a.referrerPolicy="no-referrer";
    a.title=link.kind === "map_search" ? "Search Google Maps and confirm the correct place" :
      link.kind === "directions" ? "Open Google Maps and choose your origin" : "Related research on "+url.hostname+"; not a verified booking site";
    a.setAttribute("aria-label",label+" for "+group.label+" (opens new tab)");
    links.append(a);
  }
  if (!links.childElementCount) return false;
  node.append(links);
  return true;
}
function rowLinkGroup(presentation, tableIndex, rowIndex, name) {
  if (!Array.isArray(presentation?.place_actions) || presentation.place_actions.length > 30) return null;
  const groups = presentation.place_actions.filter(g=>g?.table_index===tableIndex && g?.row_index===rowIndex && g.label===name);
  return groups.length===1 ? groups[0] : null;
}
// Optional, user-initiated public photo lookup. Never use chat history,
// provider URLs, trip dates, party data or the full user prompt as a query.
function photoSubject(group) {
  if (!group || typeof group.label!=="string" || !Array.isArray(group.links)) return null;
  const maps=group.links.filter(l=>l?.kind==="map_search").map(safeActionLink).filter(Boolean);
  if(maps.length!==1 || !group.links.some(l=>l?.kind==="related_page" && safeActionLink(l))) return null;
  const query=maps[0].searchParams.get("query"), label=group.label;
  if(query!==label && !query.startsWith(label+", ")) return null;
  const name=label.split(",")[0].trim();
  const location=(query===label ? label.split(",").slice(1).join(",") :
    query.slice(label.length+2)).split(",").map(x=>x.trim()).find(x=>x.length>=3);
  // Restrict to short public place labels, not arbitrary input or URLs.
  const safe = s=>typeof s==="string" && s.length>=3 && s.length<=100 &&
    /^[\p{L}\p{M}\p{N} .&'’()/-]+$/u.test(s) && !/\d{5,}|https?|www\./i.test(s);
  if(!safe(name)||!safe(location)||name.toLowerCase()===location.toLowerCase()) return null;
  return {name,location};
}
function photoWords(value) {
  return String(value||"").normalize("NFKD").replace(/\p{M}/gu,"").toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu," ").trim();
}
function photoContains(text, phrase) {
  return (" "+photoWords(text)+" ").includes(" "+photoWords(phrase)+" ");
}
function commonsUrl(raw, host, prefix) {
  try {
    if(typeof raw!=="string" || raw.length>2048) return null;
    const u=new URL(raw);
    return u.protocol==="https:" && u.hostname===host && !u.username && !u.password && !u.port &&
      !u.search && !u.hash && u.pathname.startsWith(prefix) ? u.href : null;
  } catch (_) { return null; }
}
function metadataText(value) {
  // Never interpret the provider's HTML. For author and location matching
  // strip markup to plain text and render with textContent only.
  return typeof value==="string" && value.length<=12000 ?
    value.replace(/<[^>]*>/g," ").replace(/\s+/g," ").trim() : "";
}
function chooseCommonsPhoto(data, subject) {
  const pages=data?.query?.pages;
  if(!Array.isArray(pages) || pages.length>5) return null;
  for(const page of pages) {
    const info=page?.imageinfo?.[0], title=page?.title, meta=info?.extmetadata;
    if(typeof title!=="string" || !title.startsWith("File:") || title.length>240 ||
       !photoContains(title,subject.name) ||
       /\b(?:logo|flag|map|diagram|illustration|coat of arms|floor plan)\b/i.test(title) ||
       !["image/jpeg","image/png","image/webp"].includes(info?.mime)) continue;
    const geography=[title,metadataText(meta?.ImageDescription?.value),metadataText(meta?.Categories?.value)].join(" ");
    if(!photoContains(geography,subject.location)) continue;
    const image=commonsUrl(info.thumburl,"upload.wikimedia.org","/wikipedia/commons/");
    const source=commonsUrl(info.descriptionurl,"commons.wikimedia.org","/wiki/File:");
    const licenseName=metadataText(meta?.LicenseShortName?.value);
    const author=metadataText(meta?.Artist?.value);
    const license=commonsUrl(meta?.LicenseUrl?.value,"creativecommons.org","/");
    // Only known reusable Creative Commons licenses, with matching canonical
    // license URL and nonempty attribution. Omit other or ambiguous files.
    const licensePath={"CC BY 4.0":"/licenses/by/4.0/","CC BY-SA 4.0":"/licenses/by-sa/4.0/",
      "CC BY 3.0":"/licenses/by/3.0/","CC BY-SA 3.0":"/licenses/by-sa/3.0/","CC0":"/publicdomain/zero/1.0/"}[licenseName];
    if(!image||!source||!license||!licensePath||new URL(license).pathname.replace(/\/?$/,"/")!==licensePath||
       !author||author.length>300) continue;
    return {image,source,license,licenseName,author,title:title.slice(5)};
  }
  return null;
}
async function loadCommonsPhoto(subject) {
  const params=new URLSearchParams({action:"query",generator:"search",gsrnamespace:"6",gsrlimit:"5",
    gsrsearch:'"'+subject.name+'" "'+subject.location+'"',prop:"imageinfo",
    iiprop:"url|mime|extmetadata",iiurlwidth:"640",iiextmetadatafilter:"Artist|LicenseShortName|LicenseUrl|ImageDescription|Categories",
    format:"json",formatversion:"2",origin:"*"});
  const controller=new AbortController(), timeout=setTimeout(()=>controller.abort(),8000);
  try {
    const response=await fetch("https://commons.wikimedia.org/w/api.php?"+params.toString(),
      {credentials:"omit",referrerPolicy:"no-referrer",redirect:"error",signal:controller.signal});
    if(!response.ok) return null;
    return chooseCommonsPhoto(await response.json(),subject);
  } finally { clearTimeout(timeout); }
}
function photoAnchor(label,url) {
  const a=el("a",label); a.href=url; a.target="_blank"; a.rel="noopener noreferrer"; a.referrerPolicy="no-referrer";
  return a;
}
function appendPhotoControl(node,group) {
  const subject=photoSubject(group);
  if(!subject) return;
  const panel=el("div",undefined,"place-photo");
  const button=el("button","Load photo","secondary photo-load");
  button.type="button";
  button.title="Search Wikimedia Commons for this public place; sends its name and location to Wikimedia";
  button.setAttribute("aria-label","Load Wikimedia Commons photo for "+subject.name+" (external request)");
  const note=el("p","Wikimedia receives the public place name and location when you load a photo.","visual-note photo-notice");
  const status=el("p","","visual-note photo-status"); status.setAttribute("role","status");
  button.addEventListener("click",async()=>{
    if(button.disabled) return;
    button.disabled=true; button.textContent="Loading photo…"; status.textContent="";
    try {
      const photo=await loadCommonsPhoto(subject);
      if(!photo) { status.textContent="No matching reusable photo found."; button.textContent="Photo unavailable"; return; }
      const figure=el("figure",undefined,"photo-figure");
      const img=el("img",undefined,"travel-photo");
      img.alt=photo.title; img.loading="lazy"; img.decoding="async"; img.referrerPolicy="no-referrer";
      const caption=el("figcaption",undefined,"photo-credit");
      caption.append(photoAnchor("Photo source",photo.source),document.createTextNode(" · "+photo.author+" · "),
        photoAnchor(photo.licenseName,photo.license),document.createTextNode(" · Match by title/location; check source."));
      img.addEventListener("error",()=>{figure.hidden=true;status.textContent="Photo could not be loaded.";});
      figure.append(img,caption); panel.append(figure); img.src=photo.image;
      button.hidden=true; note.hidden=true;
    } catch (_) { status.textContent="Photo lookup unavailable. Your trip advice is unchanged."; button.textContent="Photo unavailable"; }
  });
  panel.append(button,note,status); node.append(panel);
}

// Split existing canonical renderer labels, without summarizing or changing
// the text. Unknown layouts keep the original single paragraph.
function detailParagraph(node, text, className="visual-detail") {
  const p=el("p",undefined,className);
  inline(p,text);
  node.append(p);
}
function labelledDetails(node, text, kind) {
  const labels=kind==="destinations"
    ? ["Highlights:", "Nonstop route indicated.", "Nonstop route reported, not confirmed.", "Source-reported maximum flight duration:",
       "Source-reported drive estimate:", "Estimated maximum flight duration (source estimate):",
       "Estimated drive (source estimate):", "Still to verify:", "Checks:"]
    : ["Family-friendly:", "Parking:", "Vegetarian breakfast:", "Other relevant amenities:",
       "Indicative nightly rate:", "Indicative nightly price:", "Comparable nightly pricing is not established.",
       "At that rate,", "This is not the family total;", "Even one room at this rate",
       "If one room at this rate", "The price unit is unclear;",
       "The price and budget currencies differ;", "Room occupancy, taxes, inclusions and availability are unconfirmed."];
  // The typed hotel renderer repeats positive amenity statuses inside
  // its generated budget suffix. In the visual only, remove those exact
  // duplicates when the same positive status was already shown for this
  // hotel. A negative/unknown status never qualifies. The original table
  // and copied answer retain the full text.
  if(kind==="hotels"){
    const suffix=text.match(/((?: Family facilities indicated\.)?(?: Parking indicated\.)?(?: Vegetarian breakfast indicated\.)?) Room occupancy, taxes, inclusions and availability are unconfirmed\./);
    if(suffix && suffix[1]){
      const head=text.slice(0,suffix.index);
      let repeated=suffix[1];
      for(const [status,sentence] of [
        ["Family-friendly: indicated"," Family facilities indicated."],
        ["Parking: indicated"," Parking indicated."],
        ["Vegetarian breakfast: indicated"," Vegetarian breakfast indicated."]]){
        if(head.includes(status+".") || head.includes(status+" · "))
          repeated=repeated.replace(sentence,"");
      }
      text=head+repeated+text.slice(suffix.index+suffix[1].length);
    }
  }
  // A label must occur at a canonical sentence boundary; e.g. Parking
  // within a status sentence or rate basis is not split.
  const boundaries=[];
  for (const label of labels) {
    let start=text.indexOf(label);
    while (start!==-1) {
      if (start>0 && text.slice(start-2,start)===". ") boundaries.push(start);
      start=text.indexOf(label,start+label.length);
    }
  }
  const starts=[0,...new Set(boundaries.sort((a,b)=>a-b)),text.length];
  for(let i=0;i<starts.length-1;i++){
    const part=text.slice(starts[i],starts[i+1]).trim();
    if (!part) continue;
    const price=/^(?:Indicative nightly (?:rate|price):|At that rate,)/.test(part);
    const caution=/^(?:Still to verify:|Checks:|This is not the family total;|Even one room at this rate|If one room at this rate|The price unit is unclear;|The price and budget currencies differ;|Room occupancy, taxes, inclusions and availability are unconfirmed\.)/.test(part);
    // The canonical amenity sentence has explicit status labels and separators.
    // Keep the exact wording and punctuation; unfamiliar or qualified forms
    // remain ordinary prose rather than being interpreted as a positive badge.
    if (kind==="hotels" && renderAmenityStatuses(node,part)) continue;
    const key=part.match(/^(Highlights:|Other relevant amenities:|Estimated drive \(source estimate\):|Source-reported drive estimate:|Estimated maximum flight duration \(source estimate\):|Source-reported maximum flight duration:)( +)(.+)$/);
    if (key) {
      const p=el("p",undefined,"visual-detail visual-key-fact");
      p.append(el("strong",key[1]),document.createTextNode(key[2]));
      inline(p,key[3]); node.append(p); continue;
    }
    detailParagraph(node,part,"visual-detail"+(price?" visual-rate":caution?" visual-qualification":""));
  }
}
function renderAmenityStatuses(node, text) {
  // Only an entire canonical status sentence is interpreted. In particular,
  // "indicated, but ..." must not be styled as an uncomplicated positive.
  const m=text.match(/^((?:Family-friendly|Parking|Vegetarian breakfast): (?:indicated|not verified|not indicated)(?: · (?:Family-friendly|Parking|Vegetarian breakfast): (?:indicated|not verified|not indicated))*)\.(?: (.*))?$/);
  if (!m) return false;
  const statuses=m[1].split(" · ");
  if (statuses.length<2 || new Set(statuses.map(s=>s.split(":")[0])).size!==statuses.length) return false;
  const p=el("p",undefined,"visual-detail amenity-status-line");
  statuses.forEach((status,i)=>{
    if(i) p.append(document.createTextNode(" · "));
    // Use neutral styling for ALL statuses: indicated does not mean verified.
    p.append(el("span",status,"amenity-status"));
  });
  p.append(document.createTextNode("."));
  node.append(p);
  if(m[2]) detailParagraph(node,m[2]);
  return true;
}
function itineraryDetails(node, text) {
  // Only split the canonical day format. Keep every activity and all
  // travel/consideration notes, including negative qualifications.
  if (!text.startsWith("- ")) return detailParagraph(node,text);
  const markers=[...text.matchAll(/ (Travel: |Keep in mind: )/g)];
  if (markers.length>2 || new Set(markers.map(m=>m[1])).size!==markers.length ||
      (markers.length===2 && markers[0][1]!=="Travel: ")) return detailParagraph(node,text);
  const end=markers.length?markers[0].index:text.length;
  const activities=text.slice(2,end).split(" - ");
  if (activities.some(a=>!a.trim())) return detailParagraph(node,text);
  const list=el("ul",undefined,"day-activities");
  for(const activity of activities){
    const li=el("li"); inline(li,activity); list.append(li);
  }
  // All activities remain visible: a safety condition can occur inside
  // any activity. Compactness comes from layout, not discarding words.
  node.append(list);
  markers.forEach((marker,i)=>{
    const part=text.slice(marker.index+1,i+1<markers.length?markers[i+1].index:text.length);
    detailParagraph(node,part,"visual-detail "+(marker[1]==="Travel: "?"visual-travel":"visual-qualification"));
  });
}
function visualCards(table, index, presentation) {
  const isTimeline=table.kind==="itinerary";
  const container=el("div",undefined,isTimeline?"travel-timeline":"travel-cards");
  const symbol={destinations:"⌖",hotels:"▤",hotel_comparison:"▤",itinerary:""}[table.kind];
  table.rows.forEach((row,i)=>{
    const item=el("section",undefined,isTimeline?"timeline-day":"travel-card");
    const top=el("div",undefined,"visual-card-head");
    if (symbol) {
      const picture=el("span",symbol,"place-symbol");
      picture.setAttribute("aria-hidden","true");
      top.append(picture);
    }
    const header=el("h3",undefined,"visual-card-title");
    inline(header,row[0]); top.append(header);
    item.append(top);
    const group=rowLinkGroup(presentation,index,i,row[0]);
    if(!isTimeline) appendPhotoControl(item,group);
    for(let j=1;j<row.length;j++){
      if (table.kind==="hotels" && j===1) detailParagraph(item,row[j],"visual-location");
      else if (isTimeline) itineraryDetails(item,row[j]);
      else labelledDetails(item,row[j],table.kind);
    }
    appendPlaceLinks(item,group);
    container.append(item);
  });
  if (container.querySelector(".place-links"))
    container.append(el("p","Map links search by name; confirm the correct place. Directions let you choose your origin.","visual-note"));
  return container;
}
function appendCostDistribution(box, table, points, upperSum) {
  const canvas=el("canvas",undefined,"cost-distribution");
  canvas.width=640; canvas.height=24;
  // The textual shares and exact estimates below remain accessible even if
  // the canvas is unsupported or unavailable. No inline style or chart CDN.
  const ctx=typeof canvas.getContext==="function" ? canvas.getContext("2d") : null;
  if(!ctx) return;
  const colors=["#176b59","#397fb0","#bc8b42","#8267a8","#637f70","#bd6955"];
  let left=0;
  points.forEach((p,i)=>{
    const end=i===points.length-1?canvas.width:left+canvas.width*p.max/upperSum;
    ctx.fillStyle=colors[i]; ctx.fillRect(left,0,end-left,canvas.height); left=end;
  });
  canvas.setAttribute("role","img");
  canvas.setAttribute("aria-label","Distribution of displayed upper estimates: "+table.rows.map((r,i)=>
    r[0]+" "+(100*points[i].max/upperSum).toFixed(1)+" percent").join(", "));
  box.append(canvas);
}
function visualCostChart(table, index, presentation) {
  if (!Array.isArray(presentation?.cost_charts) || presentation.cost_charts.length > 4) return null;
  const charts=presentation.cost_charts.filter(c=>c?.table_index===index);
  if (charts.length!==1) return null;
  const chart=charts[0];
  if (!/^[A-Z]{3}$/.test(chart.currency) || !Array.isArray(chart.bars) ||
      chart.bars.length!==table.rows.length || chart.bars.length>6) return null;
  // Decimal strings come from the backend; never use floats for the
  // displayed amounts. Number conversion is solely to draw meter lengths.
  const decimal = v => typeof v==="string" && /^\d+(?:\.\d+)?$/.test(v) ? Number(v) : NaN;
  const points=chart.bars.map((b,i)=>({index:b?.row_index,min:decimal(b?.minimum),max:decimal(b?.maximum)}));
  if (points.some((b,i)=>b.index!==i || !Number.isFinite(b.min) || !Number.isFinite(b.max) ||
      b.min<0 || b.max<b.min || b.max>1e12)) return null;
  const scale=Math.max(...points.map(b=>b.max));
  if (!(scale>0)) return null;
  // Defensive parity: compare the bars to the canonical rendered currency
  // and amounts; malformed metadata falls back to the unchanged cost table.
  const amount = /^(?:([A-Z]{3}) )([0-9,]+(?:\.\d+)?)(?:–([A-Z]{3}) ([0-9,]+(?:\.\d+)?))? \(illustrative whole-party estimate\)\./;
  if (new Set(table.rows.map(row=>row[0])).size!==table.rows.length || table.rows.some((row,i)=>{
    const m=row[1]?.match(amount);
    return !m || m[1]!==chart.currency || (m[3] && m[3]!==chart.currency) ||
      Number(m[2].replaceAll(",",""))!==points[i].min ||
      Number((m[4]||m[2]).replaceAll(",",""))!==points[i].max;
  })) return null;
  const upperSum=points.reduce((sum,p)=>sum+p.max,0);
  const box=el("div",undefined,"cost-visual");
  box.append(el("p","Estimated costs ("+chart.currency+"). Lower and upper estimates use the same scale; not a total. Shares are based on the displayed upper estimates, not your trip budget.","visual-note"));
  appendCostDistribution(box,table,points,upperSum);
  const legend=el("div",undefined,"cost-legend");
  legend.append(el("span","Lower estimate","cost-legend-lower"),el("span","Upper estimate","cost-legend-upper"));
  box.append(legend);
  table.rows.forEach((row,i)=>{
    const card=el("div",undefined,"cost-row");
    const heading=el("div",undefined,"cost-heading");
    const title=el("h3",undefined,"visual-card-title"); inline(title,row[0]);
    const share=(100*points[i].max/upperSum).toFixed(1)+"%";
    heading.append(title,el("span",share,"cost-share cost-category-"+i)); card.append(heading);
    const lower=el("meter",undefined,"cost-min-meter");
    lower.min=0; lower.max=scale; lower.value=points[i].min;
    lower.setAttribute("aria-label",row[0]+" lower estimate, "+chart.currency);
    card.append(lower);
    const meter=el("meter",undefined,"cost-meter");
    meter.min=0; meter.max=scale; meter.value=points[i].max;
    meter.setAttribute("aria-label",row[0]+" upper estimate, "+chart.currency);
    card.append(meter);
    const price=row[1].match(amount)[0];
    detailParagraph(card,price,"visual-detail visual-rate");
    const assumptions=row[1].slice(price.length).trim();
    if(assumptions) detailParagraph(card,assumptions,"visual-detail visual-qualification");
    box.append(card);
  });
  return box;
}
function enhanceTable(wrap, match, presentation) {
  if (!match) return wrap;
  const {table,index}=match;
  const expected={destinations:2,hotels:3,hotel_comparison:2,itinerary:2,costs:2}[table.kind];
  if (!expected || table.columns.length!==expected) return wrap;
  const visual=table.kind==="costs" ? visualCostChart(table,index,presentation) : visualCards(table,index,presentation);
  if (!visual) return wrap;
  const section=el("section",undefined,"rich-presentation");
  section.setAttribute("aria-label",{destinations:"Destination comparison",hotels:"Hotel options",
    hotel_comparison:"Hotel comparison",itinerary:"Daily itinerary",costs:"Cost breakdown"}[table.kind]);
  const controls=el("div",undefined,"visual-controls");
  const label=table.kind==="costs"?"Chart":table.kind==="itinerary"?"Timeline":"Cards";
  const toggle=el("button","Table view","secondary visual-toggle");
  toggle.type="button"; toggle.setAttribute("aria-pressed","false");
  wrap.hidden=true;
  toggle.addEventListener("click",()=>{
    const showTable=wrap.hidden;
    wrap.hidden=!showTable; visual.hidden=showTable;
    toggle.textContent=showTable?label+" view":"Table view";
    toggle.setAttribute("aria-pressed",String(showTable));
  });
  controls.append(toggle); section.append(controls,visual,wrap);
  return section;
}
function appendStandaloneLinks(bubble, presentation, message) {
  if (presentation?.version!==1 || !Array.isArray(presentation.place_actions) || presentation.place_actions.length>30) return;
  const groups=presentation.place_actions.filter(g=>g?.table_index===null && g?.row_index===null &&
    typeof g.label==="string" && g.label.length>0 && message.includes(g.label));
  if(groups.length!==1) return;
  const panel=el("div",undefined,"standalone-place");
  panel.append(el("h3",groups[0].label,"visual-card-title"));
  appendPhotoControl(panel,groups[0]);
  if(appendPlaceLinks(panel,groups[0])) {
    panel.append(el("p","Map links search by name; confirm the correct place.","visual-note"));
    bubble.append(panel);
  }
}
function appendCopy(bubble,message) {
  if (!navigator.clipboard?.writeText) return;
  const button=el("button","Copy answer","secondary copy-answer");
  button.type="button";
  button.addEventListener("click",async()=>{
    try { await navigator.clipboard.writeText(message); button.textContent="Copied"; }
    catch (_) { button.textContent="Copy unavailable"; }
  });
  bubble.append(button);
}
function rich(node, value, presentation) {
  const wholeReply=String(value);
  const lines = wholeReply.split(/\r?\n/);
  let list = null;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i], clean = line.trim();
    if (!clean) { list = null; continue; }
    const heading = clean.match(/^(#{1,6})\s+(.*)$/);
    const bullet = clean.match(/^[-*]\s+(.*)$/);
    const numbered = clean.match(/^\d+[.)]\s+(.*)$/);
    if (clean.includes("|") && i+1 < lines.length && /^\s*\|?[\s:\-|]+\|?\s*$/.test(lines[i+1]) && lines[i+1].includes("-")) {
      const start=i;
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
      i--; table.append(tbody); wrap.append(table);
      const match=visualMatch(presentation,lines.slice(start,i+1).join("\n"),wholeReply);
      node.append(enhanceTable(wrap,match,presentation)); list=null; continue;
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
function appendMessage(role, message, meta, sources, presentation) {
  $("welcome")?.remove();
  const turn = el("article",undefined,"turn "+role);
  if (role === "assistant") turn.append(el("div","✳","avatar"));
  const bubble=el("div",undefined,"bubble");
  if (role==="assistant") {
    rich(bubble,message,presentation);
    appendStandaloneLinks(bubble,presentation,message);
    if (bubble.querySelector(".rich-presentation, .standalone-place")) appendCopy(bubble,message);
    appendSources(bubble, sources);
  } else bubble.textContent=message;
  if (meta) bubble.append(el("div",meta,"turn-meta"));
  turn.append(bubble); chat.append(turn); scrollEnd(); return bubble;
}
function row(dl,label,value) {
  if (value === null || value === undefined || value === "" || (Array.isArray(value) && !value.length)) return;
  const item=el("div"); item.append(el("dt",label),el("dd",Array.isArray(value)?value.join(", "):value)); dl.append(item);
}
function showState(data) {
  if (typeof data.session_active === "boolean") hostedSessionActive = data.session_active;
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
  if (hostedSessionActive !== null) payload.expected_session_active = hostedSessionActive;
  $("message").value="";
  appendMessage("user",message); setBusy(true);
  try {
    const result=await api("/api/chat",payload);
    const turn=(result.metrics||[]).find(m=>m.stage==="turn");
    const bubble = appendMessage("assistant",result.reply,turn ? (result.actions.join(", ")||"Concierge")+" · "+turn.elapsed_seconds.toFixed(1)+"s":null, result.sources, result.presentation);
    appendEvaluation(bubble, result.evaluation);
    showState(result); showDiagnostics(result);
  } catch (error) {
    if (sessionRecoveryNeeded(error)) {
      // Restore the draft in memory; do not persist it, infer trip context,
      // or silently resend it after refresh.
      $("message").value = message;
      try {
        const active = await refreshHostedSession();
        appendMessage("assistant", active
          ? "Your session has been refreshed. Your saved trip details are active; review them and send your message again."
          : "Your previous trip expired. Your message is still in the input box; please set up the trip again before continuing.");
      } catch (_) {
        appendMessage("assistant","Session refresh failed. Copy your pending message before reloading the planner.").classList.add("error-message");
      }
      return;
    }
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
  catch(error){
    if (sessionRecoveryNeeded(error)) {
      try { await refreshHostedSession(); appendMessage("assistant","Session refreshed. Review your trip details, then choose New trip again if needed."); }
      catch (_) { appendMessage("assistant","Session refresh failed. Reload the planner.").classList.add("error-message"); }
    } else appendMessage("assistant",error.message).classList.add("error-message");
  }
  finally{setBusy(false);}
});
api("/api/state").then(data=>{showState(data); if(data.context?.origin||data.context?.destination) {
  const sub=$("welcome")?.querySelector("p");if(sub)sub.textContent="Your existing trip details are still active. Continue the conversation, or start a new trip. Previous messages are not restored when the page reloads.";
}}).catch(async error=>{
  if (sessionRecoveryNeeded(error)) {
    try {
      const active=await refreshHostedSession();
      appendMessage("assistant",active?"Session refreshed. Your saved trip details are active.":"Your previous session is unavailable. Start a new trip.");
    } catch (_) { appendMessage("assistant","Session refresh failed. Reload the planner.").classList.add("error-message"); }
  } else appendMessage("assistant",error.message).classList.add("error-message");
});