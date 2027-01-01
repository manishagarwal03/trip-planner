// Small no-dependency DOM unit harness for the visual rendering functions.
// This does not replace real-browser layout, accessibility or CSP testing.
// Run: node --test tests/test_phase5e4_visuals.js
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

class Element {
  constructor(tag,text="",className="") {
    this.tagName=tag.toUpperCase(); this.ownText=text; this.className=className;
    this.children=[]; this.attrs={}; this.hidden=false; this.events={};
    this.classList={add:(value)=>{this.className+=" "+value;}};
  }
  append(...children){ this.children.push(...children); }
  setAttribute(key,value){this.attrs[key]=String(value);}
  addEventListener(kind,fn){this.events[kind]=fn;}
  click(){this.events.click?.();}
  get childElementCount(){return this.children.filter(c=>c.tagName!=="#TEXT").length;}
  get textContent(){return this.ownText+this.children.map(c=>c.textContent).join("");}
  set textContent(value){this.ownText=String(value);this.children=[];}
  querySelector(selector){return this.querySelectorAll(selector)[0]||null;}
  querySelectorAll(selector){
    const cls=selector.startsWith(".")?selector.slice(1):null;
    const matches=node=>cls?node.className?.split(/\s+/).includes(cls):node.tagName===selector.toUpperCase();
    return this.children.flatMap(child=>[...(matches(child)?[child]:[]),...child.querySelectorAll(selector)]);
  }
}
const filename=path.join(__dirname,"../trip_planner/ui/static/app.js");
const source=fs.readFileSync(filename,"utf8");
// Extract production renderer functions without its page initialization or
// API handlers. No reimplementation of the functions under test.
const body=source.slice(source.indexOf("function el("),source.indexOf("function appendSources("));
const sandbox={URL, navigator:{}, document:{createElement:tag=>new Element(tag),
  createTextNode:text=>new Element("#text",String(text))}};
vm.createContext(sandbox);
vm.runInContext(body,sandbox);
const table = {kind:"hotels",columns:["Stay","Location","Details"],rows:[
  ["Estate A","Chikmagalur, India","Parking: indicated. Breakfast unverified."],
  ["Estate B","Chikmagalur, India","Parking: not indicated."]]};
const markdown = sandbox.canonicalTable(table);
function group(name,row,url){
  return {table_index:0,row_index:row,label:name,links:[{kind:"map_search",url}]};
}
const map = name => "https://www.google.com/maps/search/?api=1&query="+encodeURIComponent(name);
function render(text,presentation){
  const node=new Element("div");
  sandbox.rich(node,text,presentation);
  return node;
}
test("verbatim visual cards, own row links and table toggle",()=>{
  const node=render("Intro\n\n"+markdown+"\n\n**Bottom line:** Check details.",{
    version:1,tables:[table],place_actions:[group("Estate A",0,map("Estate A")),group("Estate B",1,map("Estate B"))]});
  const cards=node.querySelectorAll(".travel-card");
  assert.equal(cards.length,2);
  assert.match(cards[0].textContent,/Breakfast unverified/);
  assert.match(cards[1].textContent,/Parking: not indicated/);
  assert.equal(cards[0].querySelector(".place-link").href,map("Estate A"));
  assert.equal(cards[1].querySelector(".place-link").href,map("Estate B"));
  const wrap=node.querySelector(".table-wrap"),visual=node.querySelector(".travel-cards"),toggle=node.querySelector(".visual-toggle");
  assert.equal(wrap.hidden,true); assert.equal(visual.hidden,false);
  toggle.click();
  assert.equal(wrap.hidden,false); assert.equal(visual.hidden,true);
  toggle.click();
  assert.equal(wrap.hidden,true); assert.equal(visual.hidden,false);
  assert.match(node.querySelector(".advisor-takeaway").textContent,/Check details/);
});
test("wrong, duplicated or unknown-version metadata cannot replace reply",()=>{
  for(const meta of [{version:2,tables:[table]},
      {version:1,tables:[{...table,rows:[["Wrong","A","B"],table.rows[1]]}]},
      {version:1,tables:[table,table]}]){
    const n=render(markdown,meta);
    assert.equal(n.querySelectorAll(".travel-card").length,0);
    assert.equal(n.querySelector(".table-wrap").hidden,false);
  }
  const n=render(markdown+"\n\n"+markdown,{version:1,tables:[table]});
  assert.equal(n.querySelectorAll(".travel-card").length,0);
});
test("unsafe or mismatched place actions are not shown",()=>{
  const n=render(markdown,{version:1,tables:[table],place_actions:[
    group("Estate A",0,"javascript:alert(1)"),
    group("Wrong estate",1,map("Wrong estate"))
  ]});
  assert.equal(n.querySelectorAll(".place-link").length,0);
});
test("cost bars preserve the exact ranges and reject tampered numbers",()=>{
  const costs={kind:"costs",columns:["Category","Estimate"],rows:[
    ["Transport","INR 5,000–INR 6,500 (illustrative whole-party estimate). Fuel."],
    ["Meals","INR 6,000–INR 9,000 (illustrative whole-party estimate). Food."]]};
  const chart={table_index:0,currency:"INR",bars:[{row_index:0,minimum:"5000",maximum:"6500"},
    {row_index:1,minimum:"6000",maximum:"9000"}]};
  const text=sandbox.canonicalTable(costs);
  const n=render(text,{version:1,tables:[costs],cost_charts:[chart]});
  assert.equal(n.querySelectorAll(".cost-meter").length,2);
  assert.equal(n.querySelectorAll(".cost-meter")[0].value,6500);
  assert.equal(n.querySelectorAll(".cost-meter")[0].max,9000);
  assert.match(n.querySelector(".cost-visual").textContent,/not a total/);
  assert.match(n.querySelector(".cost-visual").textContent,/INR 5,000–INR 6,500/);
  chart.bars[0].maximum="100";
  const bad=render(text,{version:1,tables:[costs],cost_charts:[chart]});
  assert.equal(bad.querySelectorAll(".cost-meter").length,0);
  assert.equal(bad.querySelector(".table-wrap").hidden,false);
});
test("day timeline keeps all transport and warning text in sequence",()=>{
  const plan={kind:"itinerary",columns:["Day","Plan"],rows:[
    ["Day 1: Arrival","- Drive. Travel: 5 hours."],
    ["Day 2: Forest","- Safari. Keep in mind: Confirm permits."]]};
  const n=render(sandbox.canonicalTable(plan),{version:1,tables:[plan]});
  const entries=n.querySelectorAll(".timeline-day");
  assert.equal(entries.length,2);
  assert.match(entries[0].textContent,/Day 1: Arrival.*Travel: 5 hours/);
  assert.match(entries[1].textContent,/Day 2: Forest.*Confirm permits/);
});