"use strict";

const assert=require("node:assert/strict");
const {test}=require("node:test");
const {readFileSync,existsSync}=require("node:fs");
const {createHash}=require("node:crypto");
const AlertWindow=require("../../src/web/ui/temporal.js");
const vm=require("node:vm");
const {AlertEpisodes,TelegramQueue}=require("../../src/web/ui/events.js");
const {createBench}=require("../../src/web/browser/e13.js");
const turn=()=>new Promise(resolve=>setImmediate(resolve));

test("a new source is independent while seeking keeps the previous local cooldown",()=>{
    const tracker=new AlertEpisodes();
    const alert={sample_s:1,decision:"alert",alert_level:"repeated"};
    assert.ok(tracker.observe(alert,0).notify);
    tracker.reset();
    assert.equal(tracker.observe(alert,22000).notify,false);
    tracker.newSource();
    assert.ok(tracker.observe(alert,22192).notify);
    assert.equal(tracker.observe({...alert,sample_s:2},23000),null);
});

function fixture(t) {
    t.mock.timers.enable({apis:["Date","setInterval"],now:1000});
    const states=[],calls=[];
    const queue=new TelegramQueue((count,seconds)=>states.push([count,seconds]));
    function schedule(id,results=[{code:"sent_photo"}],allowed=()=>true) {
        return queue.deliver({timestamp:Date.now(),id},queue.version,allowed,async deferred=>{
            calls.push({id,time:Date.now(),deferred});
            return results.shift();
        },()=>{});
    }
    return {queue,schedule,states,calls,async tick(ms){t.mock.timers.tick(ms);await turn();}};
}

test("switching source during cooldown sends once after the remaining wait",async t=>{
    const {schedule,states,calls,tick}=fixture(t);
    await schedule(92);
    await tick(22192);
    const next=schedule(97);
    assert.deepEqual(states.at(-1),[1,8]);
    await tick(7500);
    assert.equal(calls.length,1);
    await tick(500);
    assert.equal(await next,"sent_photo");
    assert.deepEqual(calls[1],{id:97,time:31192,deferred:true});
    assert.equal(states.at(-1)[0],0);
});

test("only a definite cooldown allows one retry, never duplicate IDs or uncertain responses",async t=>{
    const {queue,schedule,calls,tick}=fixture(t);
    const result=schedule(1,[{code:"limited",retryAfter:2},{code:"limited",retryAfter:5}]);
    await turn();
    await tick(2500);
    assert.equal(await result,"limited");
    assert.equal(calls.length,2);
    for (const code of ["limited","unknown","rejected"]) {
        queue.next=0;
        assert.equal(await schedule(2,[{code}]),code);
    }
    assert.equal(calls.length,5);
});

test("cancellation, loss of consent and expired messages never call the API",async t=>{
    const {queue,schedule,calls,tick}=fixture(t);
    await schedule(1);
    const pending=schedule(2);
    queue.cancel();
    assert.equal(await pending,"cancelled");
    let on=true;
    const pending2=schedule(3,[],()=>on);
    on=false;
    await tick(30000);
    assert.equal(await pending2,"cancelled");
    await schedule(4);
    const pending3=schedule(5);
    await tick(61000);
    assert.equal(await pending3,"expired");
    assert.deepEqual(calls.map(c=>c.id),[1,4]);
});

test("simultaneous waiters cannot claim the same slot",async t=>{
    const {schedule,tick,calls}=fixture(t);
    await schedule(0);
    await tick(1000);
    const a=schedule(1),b=schedule(2);
    await tick(29000);
    assert.equal(calls.length,2);
    await tick(30000);
    assert.deepEqual(await Promise.all([a,b]),["sent_photo","sent_photo"]);
    assert.deepEqual(calls.map(c=>c.time),[1000,31000,61000]);
});

test("file selection reuses in-flight preparation without dispatching a synthetic sample",async()=>{
    const messages=[],badge={}, bench=createBench(()=>0,()=>{});
    let worker;
    const context=vm.createContext({
        window:{e13:bench}, location:{search:""}, navigator:{gpu:{}}, URLSearchParams,
        setTimeout,clearTimeout,performance,
        document:{getElementById:id=>id==="local"?badge:null,createElement:()=>({getContext:()=>({
            drawImage(){},getImageData:()=>({data:new Uint8ClampedArray(4)})
        })})},
        Worker:class {
            constructor(){worker=this;}
            postMessage(data){messages.push(data);}
        }
    });
    vm.runInContext(readFileSync("src/web/browser/client.js","utf8"),context);
    const ai=context.window.browserAI;
    assert.equal(messages.length,0);
    const preparing=ai.prepare();
    assert.equal(ai.prepare(),preparing);
    const prediction=ai.predict({width:1,height:1});
    assert.equal(messages.length,1);
    assert.equal(messages[0].pixels,undefined);
    worker.onmessage({data:{result:{device:"webgpu"}}});
    await turn();
    assert.equal(bench.snapshot().preparation.device,"webgpu");
    assert.equal(messages.length,2);
    assert.equal(messages[1].prepare,false);
    worker.onmessage({data:{result:{device:"webgpu",decision:"alert"}}});
    assert.equal((await prediction).decision,"alert");
    ai.prepare();
    assert.equal(messages.length,2);
});

// Optional recorded E13 sessions. Treat each observed segment as a new source.
for (const [file,recovered,sha] of [
    ["E13_results.json",97,"e14b6f9f479f82a81747312109f9481beb4ad79a7a0b640cf2a2cf7bd572ed1f"],
    ["E13_results_gpu.json",139,"91efbb18fe538290404e2df7737f52b5d937e3fe452432cb9dbc5a85e919ccb8"]
]) {
    const path="runs/e13/"+file;
    const recorded=existsSync(path) && createHash("sha256").update(readFileSync(path)).digest("hex")===sha;
    test("replay source changes in "+file,{skip:!recorded},async t=>{
        const data=JSON.parse(readFileSync(path,"utf8"));
        const {schedule,tick,calls}=fixture(t);
        const episodes=new AlertEpisodes(),votes=new AlertWindow(),pending=[];
        let segment,now=0;
        const local=[];
        for (const sample of data.samples) {
            if (sample.segment!==segment) {
                episodes.newSource();
                votes.reset();
                segment=sample.segment;
            }
            const next=Math.round(sample.start_ms+sample.processing_ms);
            await tick(next-now);
            now=next;
            const state=votes.observe(sample.decision,sample.source_s);
            assert.equal(state.alert_level,sample.level);
            const action=episodes.observe({decision:sample.decision,...state},now);
            if (action?.notify) {
                local.push(sample.index);
                pending.push(schedule(sample.index));
            }
        }
        await tick(30000);
        const previous=data.requests.map(r=>r.sample);
        assert.deepEqual(local,[...previous,recovered].sort((a,b)=>a-b));
        assert.deepEqual(calls.map(c=>c.id),local);
        assert.ok(calls.find(c=>c.id===recovered).deferred);
        assert.ok(calls.slice(1).every((c,i)=>c.time-calls[i].time>=30000));
        assert.ok((await Promise.all(pending)).every(s=>s==="sent_photo"));
        t.diagnostic(JSON.stringify({samples:data.samples.length,local,simulated:calls.length,
            deferred:calls.filter(c=>c.deferred).map(c=>c.id)}));
    });
}
