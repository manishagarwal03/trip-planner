"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
class Element {
  constructor(tag,text=""){this.tagName=tag.toUpperCase();this.ownText=text;this.children=[];this.attrs={};this.events={};this.hidden=false;this.className="";}
  append(...children){this.children.push(...children);}
  setAttribute(k,v){this.attrs[k]=String(v);}
  addEventListener(k,fn){this.events[k]=fn;}
  get textContent(){return this.ownText+this.children.map(x=>x.textContent).join("");}
  set textContent(v){this.ownText=String(v);this.children=[];}
  getContext(){ if(this.tagName!=="CANVAS") return null; const self=this; self.drawn=[]; return {fillStyle:"",fillRect(x,y,w,h){self.drawn.push([x,y,w,h]);}}; }
  get childElementCount(){return this.children.filter(c=>c.tagName!=="#TEXT").length;}
  querySelectorAll(s){const match=n=>s.startsWith(".")?n.className.split(/\s+/).includes(s.slice(1)):n.tagName===s.toUpperCase();return this.children.flatMap(c=>[...(match(c)?[c]:[]),...c.querySelectorAll(s)]);}
  querySelector(s){return this.querySelectorAll(s)[0]||null;}
}
const source=fs.readFileSync(path.join(__dirname,"../trip_planner/ui/static/app.js"),"utf8");
const sandbox={URL,URLSearchParams,AbortController,setTimeout,clearTimeout,navigator:{},
  document:{createElement:t=>new Element(t),createTextNode:t=>new Element("#text",String(t))}};
vm.createContext(sandbox);
vm.runInContext(source.slice(source.indexOf("function el("),source.indexOf("function appendSources(")),sandbox);
function group(label,query){
  return {table_index:0,row_index:0,label,links:[
    {kind:"map_search",url:"https://www.google.com/maps/search/?api=1&query="+encodeURIComponent(query)},
    {kind:"related_page",url:"https://example.com/public-place"}]};
}
const subject={name:"Kabini",location:"India"};
function result(){
  return {query:{pages:[{title:"File:Kabini river.jpg",imageinfo:[{
    mime:"image/jpeg",thumburl:"https://upload.wikimedia.org/wikipedia/commons/thumb/a/ab/Kabini.jpg/640px-Kabini.jpg",
    descriptionurl:"https://commons.wikimedia.org/wiki/File:Kabini_river.jpg",
    extmetadata:{Artist:{value:"<a>Photographer</a>"},LicenseShortName:{value:"CC BY-SA 4.0"},
      LicenseUrl:{value:"https://creativecommons.org/licenses/by-sa/4.0/"},ImageDescription:{value:"Kabini in India"}}}]}]}};
}
test("photo query is derived from grounded public place links, not chat text",()=>{
  assert.equal(sandbox.photoSubject(group("Kabini, India","Kabini, India")).name,"Kabini");
  assert.equal(sandbox.photoSubject(group("Example Resort","Example Resort, Kabini, India")).location,"Kabini");
  assert.equal(sandbox.photoSubject(group("Kabini, India","Somewhere else")),null);
  assert.equal(sandbox.photoSubject(group("Kabini","Kabini")),null);
  assert.equal(sandbox.photoSubject({...group("Kabini, India","Kabini, India"),links:[]}),null);
  assert.equal(sandbox.photoSubject(group("secret@example.com, India","secret@example.com, India")),null);
});
test("photo selection requires matching title, geography, safe source and license",()=>{
  const photo=sandbox.chooseCommonsPhoto(result(),subject);
  assert.equal(photo.author,"Photographer");
  assert.equal(photo.licenseName,"CC BY-SA 4.0");
  for(const alter of [
    p=>p.title="File:Unrelated resort.jpg",
    p=>p.imageinfo[0].extmetadata.ImageDescription.value="Different country",
    p=>p.imageinfo[0].thumburl="https://evil.example/photo.jpg",
    p=>p.imageinfo[0].descriptionurl="https://evil.example/file",
    p=>p.imageinfo[0].extmetadata.LicenseUrl.value="https://creativecommons.org/licenses/by-nd/4.0/",
    p=>p.imageinfo[0].extmetadata.Artist.value="",
    p=>p.title="File:Kabini map.jpg",
    p=>p.imageinfo[0].mime="image/svg+xml"
  ]){
    const bad=result();alter(bad.query.pages[0]);assert.equal(sandbox.chooseCommonsPhoto(bad,subject),null);
  }
});
test("no external fetch until user clicks; sends only place query, renders attributed image",async()=>{
  let calls=[];
  sandbox.fetch=async(url,opts)=>{calls.push([url,opts]);return {ok:true,json:async()=>result()};};
  const node=new Element("div");sandbox.appendPhotoControl(node,group("Kabini, India","Kabini, India"));
  assert.equal(calls.length,0);assert.equal(node.querySelector("img"),null);
  await node.querySelector("button").events.click();
  assert.equal(calls.length,1);
  const url=new URL(calls[0][0]);
  assert.equal(url.hostname,"commons.wikimedia.org");
  assert.equal(url.searchParams.get("gsrsearch"),'"Kabini" "India"');
  assert.equal(calls[0][1].credentials,"omit");
  assert.equal(calls[0][1].referrerPolicy,"no-referrer");
  assert.match(node.querySelector("img").src,/^https:\/\/upload\.wikimedia\.org\//);
  assert.match(node.textContent,/Photographer.*CC BY-SA 4.0/);
});
test("failed lookup shows no photo and does not modify existing advice",async()=>{
  sandbox.fetch=async()=>{throw new Error("network");};
  const node=new Element("div","Budget unconfirmed.");
  sandbox.appendPhotoControl(node,group("Kabini, India","Kabini, India"));
  await node.querySelector("button").events.click();
  assert.equal(node.querySelector("img"),null);
  assert.match(node.textContent,/Budget unconfirmed.*Photo lookup unavailable/);
});
test("range chart shows lower and upper values with share of upper estimates",()=>{
  const table={kind:"costs",columns:["Category","Estimate"],rows:[
    ["Meals","INR 1,000–INR 2,000 (illustrative whole-party estimate). Check meals."],
    ["Accommodation","INR 4,000–INR 6,000 (illustrative whole-party estimate). Check taxes."]]};
  const chart={table_index:0,currency:"INR",bars:[
    {row_index:0,minimum:"1000",maximum:"2000"},{row_index:1,minimum:"4000",maximum:"6000"}]};
  const n=sandbox.visualCostChart(table,0,{cost_charts:[chart]});
  assert.equal(n.querySelectorAll(".cost-min-meter")[0].value,1000);
  assert.equal(n.querySelectorAll(".cost-meter")[1].value,6000);
  assert.equal(n.querySelectorAll(".cost-share")[0].textContent,"25.0%");
  assert.equal(n.querySelectorAll(".cost-share")[1].textContent,"75.0%");
  assert.deepEqual(n.querySelector("canvas").drawn,[[0,0,160,24],[160,0,480,24]]);
  assert.match(n.querySelector("canvas").attrs["aria-label"],/Meals 25.0 percent/);
  assert.match(n.textContent,/not your trip budget/);
  assert.match(n.textContent,/Check taxes/);
  chart.bars[1].minimum="5000";
  assert.equal(sandbox.visualCostChart(table,0,{cost_charts:[chart]}),null);
});