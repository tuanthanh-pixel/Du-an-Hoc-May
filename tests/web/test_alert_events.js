"use strict";

const assert=require("node:assert/strict");
const {test}=require("node:test");
const fs=require("node:fs");
const vm=require("node:vm");
const {createRequire}=require("node:module");
const path=require("node:path");
const {IDBFactory}=createRequire(path.resolve("src/web/browser/package.json"))("fake-indexeddb");
const AlertWindow=require("../../src/web/ui/temporal.js");
const {AlertEpisodes,eventCaption}=require("../../src/web/ui/events.js");

function decision(seconds,level="initial") {
    return {sample_s:seconds, alert_level:level, decision:"alert", time:String(seconds),
        source:"example.mp4",background_risk:.08,boxes:[]};
}

test("one notification per episode, even if there is a short interruption",()=>{
    const tracker=new AlertEpisodes(), votes=new AlertWindow();
    const results=["alert","review","alert","alert","no_candidate","alert","alert",
        "review","review","no_candidate","alert","alert"]
        .map((d,t)=>tracker.observe({decision:d,...votes.observe(d,t)},1000*t));
    assert.deepEqual(results.map((r,i)=>r?.fresh?i:null).filter(i=>i!==null),[0,10]);
    assert.deepEqual(results.filter(r=>r?.level==="repeated").map(r=>r.notify),[true,false]);
    assert.equal(results[5],null);
});

test("new source or seek resets the event while preserving a real-time cooldown",()=>{
    const events=new AlertEpisodes();
    events.observe(decision(0),0);
    assert.ok(events.observe(decision(1,"repeated"),1000).notify);
    events.reset();
    assert.ok(events.observe(decision(100),1300).fresh);
    assert.equal(events.observe(decision(101,"repeated"),1500).notify,false);
    assert.ok(events.observe(decision(0),29000).fresh);
    assert.ok(events.observe(decision(1,"repeated"),31000).notify);
    assert.ok(events.observe(decision(7),33000).fresh);
    assert.equal(events.observe(decision(undefined),34000).level,"image");
});

test("preview includes model uncertainty and handles a warning with no visible box",()=>{
    const event={origin:"Video",timestamp:1234,score:.8,boxes:[]};
    assert.match(eventCaption(event),/Không có hộp/);
    event.boxes.push({class:"fire",confidence:.8,beta_u:.15,fp_risk:.24});
    assert.match(eventCaption(event),/Lửa.*80,0%.*15,0%.*24,0%/);
});

const turn=()=>new Promise(resolve=>setImmediate(resolve));
async function until(check) {
    for (let tries=0; tries<200; tries++) {
        if (check()) return;
        await turn();
    }
    assert.fail("Timed out waiting for IndexedDB");
}

async function viewer(indexedDB=new IDBFactory(),fetch=()=>{throw Error("Unexpected request");}) {
    const nodes={}, urls=new Map(), frames=[];
    let n=0, beeps=0;
    const node=()=>({
        children:[],textContent:"",checked:false,
        append(...items){ this.children.push(...items); },
        replaceChildren(){ this.children=[]; },
        showModal(){ this.open=true; },
        close(){ this.open=false; this.onclose?.(); },
        removeAttribute(name){ delete this[name]; },
        toBlob(fn,type){ assert.equal(type,"image/jpeg"); frames.push(fn); }
    });
    const html=fs.readFileSync("src/web/ui/index.html","utf8");
    for (const [,id] of html.matchAll(/\bid="(\w+)"/g)) nodes[id]=node();
    const context=vm.createContext({
        document:{getElementById:id=>nodes[id],createElement:node},
        window:{location:{origin:"https://canh-rung.pages.dev"}},crypto,indexedDB,fetch,FormData,AbortSignal,
        URL:{createObjectURL:b=>{const id="blob:"+ ++n; urls.set(id,b); return id;},revokeObjectURL:id=>urls.delete(id)},
        confirm:()=>true, performance, console, Blob, Date, setInterval, clearInterval,
        AudioContext:class {
            currentTime=0;
            async resume(){}
            createOscillator(){ return {frequency:{},connect:x=>x,start(){ beeps++; },stop(){}}; }
            createGain(){ return {gain:{setValueAtTime(){},linearRampToValueAtTime(){}},connect(){}}; }
        }
    });
    vm.runInContext(fs.readFileSync("src/web/ui/events.js","utf8"),context);
    await until(()=>!nodes.keepEvents.disabled);
    return {nodes,frames,urls,beeps:()=>beeps,center:context.window.alertCenter,window:context.window};
}

test("demo is local, respects mute and never enters the event history",async()=>{
    const v=await viewer();
    v.nodes.tryAlarm.onclick();
    assert.equal(v.nodes.eventDialog.open,true);
    assert.match(v.nodes.previewText.textContent,/Diễn tập/);
    assert.equal(v.beeps(),0);
    assert.equal(v.nodes.eventList.children.length,0);
    v.nodes.soundOn.checked=true;
    v.nodes.soundOn.onchange();
    await turn();
    assert.equal(v.beeps(),2);
});

test("a pending initial frame cannot replace the repeated frame, including after reset",async()=>{
    const v=await viewer();
    v.center.observe(decision(0),"video",()=>{});
    v.center.observe(decision(1,"repeated"),"video",()=>{});
    v.center.observe(decision(2,"repeated"),"video",()=>{});
    assert.equal(v.frames.length,2);
    v.center.reset();
    v.frames[1](new Blob(["new"]));
    v.frames[0](new Blob(["old"]));
    assert.equal(v.nodes.eventList.children.length,1);
    v.nodes.eventList.children[0].onclick();
    assert.equal(await v.urls.get(v.nodes.eventPhoto.src).text(),"new");
    assert.match(v.nodes.previewKind.textContent,/Telegram/);
    v.nodes.closeEvent.onclick();
    v.nodes.clearEvents.onclick();
    assert.equal(v.urls.size,0);
});

test("only opted-in records persist and clearing also removes saved snapshots",async()=>{
    const db=new IDBFactory(), v=await viewer(db);
    v.center.observe(decision(0),"video",()=>{});
    v.frames.shift()(new Blob(["private"]));
    assert.equal((await viewer(db)).nodes.eventList.children.length,0);
    v.nodes.keepEvents.checked=true;
    v.center.observe(decision(1,"repeated"),"video",()=>{});
    v.frames.shift()(new Blob(["saved"]));
    await until(()=>v.nodes.eventList.children[0]?.children[1]?.children[1]?.textContent.includes("Đã lưu"));
    const other=await viewer(db);
    assert.equal(other.nodes.eventList.children.length,1);
    other.nodes.eventList.children[0].onclick();
    assert.equal(await other.urls.get(other.nodes.eventPhoto.src).text(),"saved");
    other.nodes.clearEvents.onclick();
    await until(()=>other.nodes.storageInfo.textContent.includes("Đã xóa"));
    assert.equal((await viewer(db)).nodes.eventList.children.length,0);
});

test("memory remains bounded and clearing during JPEG encoding does not bring records back",async()=>{
    const v=await viewer();
    for (let i=0;i<32;i++) v.center.observe(decision(undefined),"image",()=>{});
    assert.equal(v.nodes.eventList.children.length,30);
    v.nodes.clearEvents.onclick();
    for (const done of v.frames) done(new Blob(["late"]));
    assert.equal(v.nodes.eventList.children.length,0);
});

test("automatic delivery requires operator opt-in and sends no source name, credentials or image in metadata",async()=>{
    const calls=[];
    const v=await viewer(undefined,async (url,{body})=>{
        calls.push(body);
        return Response.json(calls.length===1?{code:"ready",recipient:"group"}:{code:"sent"});
    });
    const {nodes}=v;
    nodes.operatorKey.value="not an operator key";
    await nodes.connectBot.onclick();
    assert.equal(calls.length,0);
    nodes.operatorKey.value="cr_"+"a".repeat(43);
    await nodes.connectBot.onclick();
    assert.equal(nodes.operatorKey.value,"");
    assert.equal(nodes.botAuto.checked,false);
    nodes.botAuto.checked=true;
    nodes.botAuto.onchange();
    nodes.tryAlarm.onclick();
    v.center.observe(decision(0),"video",()=>{});
    await v.frames.shift()(new Blob(["first"]));
    assert.equal(calls.length,1);
    v.center.observe(decision(1,"repeated"),"video",()=>{});
    await v.frames.shift()(new Blob(["evidence"]));
    assert.equal(calls.length,2);
    assert.equal(calls[1].has("photo"),false);
    assert.doesNotMatch(calls[1].get("event"),/example|cr_/);
    nodes.eventList.children[0].onclick();
    assert.match(nodes.eventNotice.textContent,/Đã gửi/);
});

test("disconnect during JPEG encoding prevents a pending upload",async()=>{
    let count=0;
    const v=await viewer(undefined,async()=>{
        count++;
        return Response.json({code:"ready",recipient:"group"});
    });
    v.nodes.operatorKey.value="cr_"+"a".repeat(43);
    await v.nodes.connectBot.onclick();
    v.nodes.botAuto.checked=true;
    v.nodes.botAuto.onchange();
    v.nodes.botPhoto.checked=true;
    v.center.observe(decision(1,"repeated"),"webcam",()=>{});
    v.nodes.disconnectBot.onclick();
    await v.frames.shift()(new Blob(["private"]));
    assert.equal(count,1);
    assert.equal(v.nodes.botPhoto.checked,false);
});

test("unconfigured bot hides the operator input and check sends no payload",async()=>{
    const calls=[];
    const v=await viewer(undefined,async(url,options)=>{
        calls.push({url,options});
        return Response.json({code:"unconfigured"},{status:503});
    });
    await v.nodes.botInfo.onclick();
    assert.equal(v.nodes.botLogin.hidden,true);
    assert.equal(v.nodes.botControls.hidden,true);
    assert.match(v.nodes.botStatus.textContent,/chưa cấu hình/);
    assert.equal(calls[0].options.body,undefined);
    assert.equal(calls[0].options.headers,undefined);
});

test("opted-in photo comes from the confirmed sample and goes only to the same-origin endpoint",async()=>{
    const calls=[];
    const v=await viewer(undefined,async(url,{body})=>{
        calls.push({url,body});
        if (!body) return Response.json({code:"unauthorized"},{status:401});
        if (JSON.parse(body.get("event")).kind==="verify") return Response.json({code:"ready",recipient:"group"});
        return Response.json({code:"sent_photo"});
    });
    await v.nodes.botInfo.onclick();
    assert.equal(v.nodes.botLogin.hidden,false);
    v.nodes.operatorKey.value="cr_"+"a".repeat(43);
    await v.nodes.connectBot.onclick();
    v.nodes.botAuto.checked=true;
    v.nodes.botAuto.onchange();
    v.nodes.botPhoto.checked=true;
    v.nodes.botPhoto.onchange();
    v.center.observe(decision(0),"video",()=>{});
    v.center.observe(decision(1,"repeated"),"video",()=>{});
    await v.frames[1](new Blob(["confirmed"],{type:"image/jpeg"}));
    await v.frames[0](new Blob(["old"]));
    assert.equal(calls.length,3);
    assert.ok(calls.every(c=>c.url==="/api/telegram"));
    assert.equal(await calls[2].body.get("photo").text(),"confirmed");
    assert.equal(JSON.parse(calls[2].body.get("event")).sharePhoto,true);
});

test("E13 times the actual send path without exporting credentials or images",async()=>{
    let now=0;
    const v=await viewer(undefined,async(url,{body})=>{
        const {kind}=JSON.parse(body.get("event"));
        if (kind==="verify") return Response.json({code:"ready",recipient:"private group"});
        now+=200;
        return Response.json({code:kind==="test"?"limited":"sent_photo"},{status:kind==="test"?429:200});
    });
    const bench=v.window.e13=require("../../src/web/browser/e13.js").createBench(()=>now,()=>{});
    v.nodes.operatorKey.value="cr_"+"a".repeat(43);
    await v.nodes.connectBot.onclick();
    assert.equal(bench.snapshot().requests.length,0);
    await v.nodes.botTest.onclick();
    v.nodes.botAuto.checked=true;
    v.nodes.botAuto.onchange();
    v.nodes.botPhoto.checked=true;
    const result={...decision(1,"repeated"),elapsed_ms:40,device:"webgpu"};
    now=300;
    const sample=bench.sample(result,"video",200);
    v.center.observe(result,"video",()=>{},sample);
    assert.equal(sample.notification,"encoding");
    now=330;
    await v.frames.shift()(new Blob(["private jpeg"],{type:"image/jpeg"}));
    const data=bench.snapshot();
    assert.equal(sample.notification,"sent_photo");
    assert.equal(data.requests[0].status,"limited");
    assert.equal(data.requests[1].request_ms,200);
    assert.equal(data.requests[1].capture_to_response_ms,330);
    assert.doesNotMatch(JSON.stringify(data),/private|cr_|example.mp4|boxes|Bearer/);
});

test("E14 defers a new video, honors revoked photo access, and can cancel a subsequent wait",async t=>{
    t.mock.timers.enable({apis:["Date","setInterval"],now:1000});
    const calls=[];
    const v=await viewer(undefined,async(url,{body})=>{
        const event=JSON.parse(body.get("event"));
        if (event.kind==="verify") return Response.json({code:"ready",recipient:"test"});
        calls.push({event,photo:body.has("photo")});
        return Response.json({code:body.has("photo")?"sent_photo":"sent"});
    });
    const {nodes,center}=v;
    nodes.operatorKey.value="cr_"+"a".repeat(43);
    await nodes.connectBot.onclick();
    nodes.botAuto.checked=true;
    nodes.botAuto.onchange();
    nodes.botPhoto.checked=true;
    nodes.botPhoto.onchange();
    function play() {
        center.newSource();
        center.observe(decision(1,"repeated"),"video",()=>{});
        return v.frames.shift()(new Blob(["private"],{type:"image/jpeg"}));
    }
    await play();
    t.mock.timers.tick(22000);
    const pending=play();
    assert.equal(nodes.outbox.hidden,false);
    assert.equal(calls.length,1);
    nodes.botPhoto.checked=false;
    nodes.botPhoto.onchange();
    nodes.botPhoto.checked=true;
    nodes.botPhoto.onchange();
    t.mock.timers.tick(8100);
    await pending;
    assert.equal(calls.length,2);
    assert.ok(calls[0].photo && !calls[1].photo);
    assert.equal(calls[1].event.deferred,true);
    assert.equal(nodes.outbox.hidden,true);
    const cancelled=play();
    nodes.cancelQueue.onclick();
    await cancelled;
    t.mock.timers.tick(31000);
    assert.equal(calls.length,2);
    assert.match(nodes.alarmHint.textContent,/hủy/);
});
