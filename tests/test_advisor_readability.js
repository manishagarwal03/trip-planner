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
test("canonical amenity labels are scannable and exact, including unknowns",()=>{
  const node=new Element("div");
  const text="Family-friendly: indicated · Parking: not verified · Vegetarian breakfast: not indicated.";
  sandbox.labelledDetails(node,text,"hotels");
  assert.equal(node.textContent,text);
  assert.equal(node.querySelectorAll(".amenity-status").length,3);
  assert.equal(node.querySelectorAll(".amenity-status")[1].textContent,"Parking: not verified");
});
test("qualified or unfamiliar statuses are never styled as simple badges",()=>{
  const node=new Element("div");
  const text="Family-friendly: indicated · Parking: indicated, but only off-site.";
  sandbox.labelledDetails(node,text,"hotels");
  assert.equal(node.textContent,text);
  assert.equal(node.querySelectorAll(".amenity-status").length,0);
});
test("key fact styling preserves the source and traffic qualifier exactly",()=>{
  const node=new Element("div");
  const text="Estimated drive (source estimate): 5h (not live traffic).";
  sandbox.labelledDetails(node,text,"destinations");
  assert.equal(node.textContent,text);
  assert.equal(node.querySelector("strong").textContent,"Estimated drive (source estimate):");
});
test("highlight list keeps every item and negative qualification",()=>{
  const node=new Element("div");
  const text="Highlights: Lake; nature trail; swimming not permitted.";
  sandbox.labelledDetails(node,text,"destinations");
  assert.equal(node.textContent,text);
});