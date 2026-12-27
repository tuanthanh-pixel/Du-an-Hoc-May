"use strict";
const assert=require("node:assert/strict");
const {test}=require("node:test");
const vm=require("node:vm");
const {readFileSync}=require("node:fs");
const {createBench}=require("../../src/web/browser/e13.js");
const {replay}=require("../../src/web/replay.js");

test("the measuring panel requires opt-in and exports a bounded, local JSON report",async()=>{
    const code=readFileSync("src/web/browser/e13.js","utf8");
    const off={window:{},location:{search:"?device=wasm"}};
    vm.runInNewContext(code,{...off,URLSearchParams});
    assert.equal(off.window.e13,undefined);
    const nodes={};
    let blob,filename;
    const context={window:{},location:{search:"?e13=1"},URLSearchParams,performance,Blob,
        URL:{createObjectURL:b=>{blob=b;return "blob:test";}},setTimeout(){},
        document:{getElementById:id=>nodes[id]??={},createElement:()=>({click(){filename=this.download;}})}};
    vm.runInNewContext(code,context);
    const bench=context.window.e13;
    assert.equal(nodes.bench.hidden,false);
    bench.prepared("wasm",820);
    assert.equal(nodes.benchDownload.disabled,true);
    const sample=bench.sample({elapsed_ms:10,sample_s:4,device:"webgpu"},"webcam",performance.now());
    bench.episode(sample,{level:"repeated",notify:false},false);
    assert.equal(nodes.benchBlocked.textContent,1);
    const queued=bench.sample({elapsed_ms:10,sample_s:6,device:"wasm"},"video",performance.now());
    bench.finish(queued,"queued");
    assert.equal(nodes.benchDownload.disabled,true);
    bench.finish(queued,"cancelled");
    assert.equal(nodes.benchDownload.disabled,false);
    const done=bench.beginRequest("test",false);
    assert.equal(nodes.benchDownload.disabled,true);
    done("sent");
    assert.equal(nodes.benchDownload.disabled,false);
    nodes.benchDownload.onclick();
    assert.equal(filename,"E13_results.json");
    assert.equal(JSON.parse(await blob.text()).preparation.elapsed_ms,820);
    assert.equal(JSON.parse(await blob.text()).requests[0].status,"sent");
});

test("seek boundaries reset the webcam clock and old measurements expire",()=>{
    const bench=createBench(()=>500,()=>{});
    const sample=n=>bench.sample({elapsed_ms:10,sample_s:n},"webcam",300);
    for (let i=0;i<1800;i++) sample(i);
    bench.segment();
    assert.equal(sample(5000).source_s,0);
    assert.equal(bench.snapshot().samples.length,1800);
    assert.equal(bench.snapshot().dropped_samples,1);
});

test("adjacent clips retain cooldown but never share evidence",()=>{
    const clip={kind:"ongoing",duration_s:5,frames:[0,1].map(time_s=>({decision:"alert",time_s}))};
    assert.deepEqual(replay([clip,clip],false).map(r=>r.notices),[1,1]);
    const rows=replay([clip,clip],true);
    assert.deepEqual(rows[1].blocked_s,[1]);
    assert.equal(rows[1].first_notice_s,null);
});
