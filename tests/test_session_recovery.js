const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");
const source = fs.readFileSync(path.join(__dirname, "../trip_planner/ui/static/app.js"), "utf8");

function fixture(active, failRefresh = false) {
  const calls = [], messages = [];
  const elements = {
    message: {value: "", focus() {}},
    "evaluation-consent": {checked: true},
    diagnostics: {replaceChildren() {}},
  };
  let cleared = 0;
  const sandbox = {
    busy: false, token: "stale", hostedSessionActive: true,
    $: name => elements[name],
    appendMessage: (role, message) => {
      messages.push([role, message]);
      return {classList: {add() {}}};
    },
    setBusy: () => {}, scrollEnd: () => {}, el: () => ({}),
    chat: {replaceChildren() {cleared++;}},
    initialWelcome: {cloneNode() {}},
    DOMParser: class {parseFromString() {return {querySelector: () => ({content:"a".repeat(64)})};}},
    fetch: async (url, opts) => {
      calls.push([url, opts.method]);
      if (url === "/api/chat") return {ok:false, json:async()=>({detail:"Refresh",code:"session_refresh_required"})};
      if (url === "/") return {ok:!failRefresh, text:async()=>"<html/>"};
      if (url === "/api/state") {
        assert.equal(opts.headers["X-Trip-Session"],"a".repeat(64));
        return {ok:true,json:async()=>({session_active:active})};
      }
      throw Error("Unexpected URL");
    },
    showState: state => {sandbox.hostedSessionActive = state.session_active;},
  };
  vm.createContext(sandbox);
  vm.runInContext(source.slice(source.indexOf("async function api("), source.indexOf("// Render only a small Markdown subset")) +
    source.slice(source.indexOf("async function send("), source.indexOf('$("compose").addEventListener')), sandbox);
  return {sandbox, calls, messages, elements, cleared:()=>cleared};
}

for (const active of [true,false]) {
  test("refresh restores draft and never replays POST; active=" + active, async () => {
    const f = fixture(active);
    await f.sandbox.send("Reduce the trip to four days");
    assert.deepEqual(f.calls,[["/api/chat","POST"],["/","GET"],["/api/state","GET"]]);
    assert.equal(f.elements.message.value,"Reduce the trip to four days");
    assert.equal(f.elements["evaluation-consent"].checked,false);
    assert.equal(f.cleared(),1);
    assert.equal(f.sandbox.hostedSessionActive,active);
    assert.match(f.messages.at(-1)[1],active ? /saved trip details are active/ : /previous trip expired/);
  });
}
test("failed refresh preserves draft; no retry", async () => {
  const f = fixture(false,true);
  await f.sandbox.send("Keep the safari");
  assert.deepEqual(f.calls,[["/api/chat","POST"],["/","GET"]]);
  assert.equal(f.elements.message.value,"Keep the safari");
  assert.match(f.messages.at(-1)[1],/Session refresh failed/);
});