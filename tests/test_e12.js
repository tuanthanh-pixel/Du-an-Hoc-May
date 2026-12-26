"use strict";

const assert=require("node:assert/strict");
const {test}=require("node:test");
const fs=require("node:fs");
const vm=require("node:vm");
const {createRequire}=require("node:module");
const path=require("node:path");
const {IDBFactory}=createRequire(path.resolve("src/e11d/package.json"))("fake-indexeddb");
const AlertWindow=require("../src/e9/temporal.js");
const {AlertEpisodes,eventCaption}=require("../src/e9/events.js");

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

async function viewer(indexedDB=new IDBFactory()) {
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
    const html=fs.readFileSync("src/e9/index.html","utf8");
    for (const [,id] of html.matchAll(/\bid="(\w+)"/g)) nodes[id]=node();
    const context=vm.createContext({
        document:{getElementById:id=>nodes[id],createElement:node},window:{},crypto,indexedDB,
        URL:{createObjectURL:b=>{const id="blob:"+ ++n; urls.set(id,b); return id;},revokeObjectURL:id=>urls.delete(id)},
        confirm:()=>true, performance, console, Blob,
        AudioContext:class {
            currentTime=0;
            async resume(){}
            createOscillator(){ return {frequency:{},connect:x=>x,start(){ beeps++; },stop(){}}; }
            createGain(){ return {gain:{setValueAtTime(){},linearRampToValueAtTime(){}},connect(){}}; }
        }
    });
    vm.runInContext(fs.readFileSync("src/e9/events.js","utf8"),context);
    await until(()=>!nodes.keepEvents.disabled);
    return {nodes,frames,urls,beeps:()=>beeps,center:context.window.alertCenter};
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
