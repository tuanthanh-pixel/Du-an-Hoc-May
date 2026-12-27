"use strict";

const assert = require("node:assert/strict");
const {readFileSync, existsSync} = require("node:fs");
const {test} = require("node:test");
const vm = require("node:vm");
const AlertWindow = require("../../src/web/ui/temporal.js");

test("a repeated alert needs current evidence, including after a negative sample", ()=>{
    const window = new AlertWindow();
    const first = window.observe("alert",0);
    assert.equal(first.alert_level,"initial");
    assert.equal(window.observe("no_candidate",1).alert_level,"no_candidate");
    assert.equal(window.observe("alert",2).alert_level,"repeated");
    assert.equal(window.observe("alert",3).alert_level,"repeated");
    const review = window.observe("review",4);
    assert.equal(review.vote_2of3,true);
    assert.equal(review.alert_level,"review");
    assert.deepEqual(first.recent,["alert"]);
});

test("gaps, rewinds and new sources clear previous votes", ()=>{
    const window = new AlertWindow();
    for (const t of [0,3,2,2]) assert.equal(window.observe("alert",t).alert_level,"initial");
    window.reset();
    assert.equal(window.observe("alert",3).alert_count,1);
});

const replay = "reports/video/e11a/with_risks/frames.csv";
test("reproduce E11a votes with no suppression of raw E8 alerts", {skip:!existsSync(replay)}, ()=>{
    const rows = readFileSync(replay,"utf8").trim().split(/\r?\n/);
    const fields = rows.shift().split(",");
    const window = new AlertWindow();
    const counts = {initial:0,repeated:0,review:0,no_candidate:0};
    let previous;
    for (const row of rows) {
        const values = row.split(",");
        const get = key=>values[fields.indexOf(key)];
        if (previous!==get("clip")) window.reset();
        previous = get("clip");
        const state = window.observe(get("e8"),Number(get("time_s")));
        counts[state.alert_level]++;
        assert.equal(state.vote_2of3,get("vote_2of3")==="alert",row);
        assert.equal(["initial","repeated"].includes(state.alert_level),get("e8")==="alert",row);
    }
    assert.equal(rows.length,534);
    assert.deepEqual(counts,{initial:25,repeated:290,review:155,no_candidate:64});
});

// Minimal DOM and decoded frames. No browser, camera or model required.
async function demo(browserAI) {
    const web = name=>readFileSync("src/web/ui/"+name,"utf8");
    const elements = {};
    const sockets = [];
    let timer;
    function node() {
        return {
            children:[], style:{}, textContent:"", paused:true, readyState:4, duration:10,
            videoWidth:3840, videoHeight:2160, currentTime:0,
            setAttribute(){}, removeAttribute(){}, querySelector:()=>node(),
            append(...items){ this.children.push(...items); },
            prepend(item){ this.children.unshift(item); },
            replaceChildren(...items){ this.children=items; },
            pause(){ this.paused=true; this.onpause?.(); },
            async play(){ this.paused=false; this.onplay?.(); },
            load(){}, toBlob(fn){ fn({size:123,width:this.width,height:this.height}); },
            getContext(){ return {drawImage(){},scale(){}}; }
        };
    }
    for (const [,id] of web("index.html").matchAll(/\bid="(\w+)"/g)) elements[id]=node();
    const context = vm.createContext({
        AlertWindow, performance, window:{browserAI,addEventListener(){}}, location:{hash:"#video"},
        document:{createElement:node, getElementById:id=>elements[id], querySelectorAll:()=>[]},
        setInterval:fn=>(timer=fn), clearInterval:()=>{timer=null;}, setTimeout(){}, clearTimeout(){},
        WebSocket:class { constructor(){ sockets.push(this); } close(){} },
        createImageBitmap:async blob=>({...blob,close(){}}),
        fetch:async ()=>({json:async ()=>({samples:[],videos:["demo 1.mp4"],device:"cpu",video_limit:256})})
    });
    const run = source=>vm.runInContext(source,context);
    if (browserAI) {
        context.fetch=()=>assert.fail("Unexpected HTTP request");
        context.URL={createObjectURL:()=>"blob:sample",revokeObjectURL(){}};
    }
    run(web("app.js"));
    await new Promise(resolve=>setImmediate(resolve));
    const predict = async ()=>({ok:true,json:async ()=>({
        decision:"alert",boxes:[],background_risk:0.1,alert_score_threshold:0.69508,
        elapsed_ms:60,alert_without_visible_box:true
    })});
    if (browserAI) await run('start({name:"demo.mp4"})');
    else {
        context.fetch = predict;
        await elements.clipList.children[0].onclick();
    }
    return {elements,context,sockets,run,predict,tick:()=>timer()};
}

test("E11d processes video and webcam frames on device, closes the camera on stop", async ()=>{
    let calls=0, stopped=false;
    const {run,context,elements,sockets,tick}=await demo({predict:async bitmap=>{
        calls++;
        return {decision:"alert",boxes:[],background_risk:.1,alert_score_threshold:.69,elapsed_ms:32};
    }});
    assert.equal(elements.videoMode.hidden,true);
    elements.player.onloadeddata();
    await new Promise(resolve=>setImmediate(resolve));
    elements.player.currentTime=1.01;
    await tick();
    assert.equal(run("current.alert_level"),"repeated");
    run('selectMode("webcam")');
    const track={stop(){stopped=true;}};
    context.navigator={mediaDevices:{getUserMedia:async ()=>({getTracks:()=>[track],getVideoTracks:()=>[track]})}};
    run("start()");
    await new Promise(resolve=>setImmediate(resolve));
    assert.equal(run("current.alert_level"),"initial");
    elements.stop.onclick();
    assert.ok(stopped);
    assert.equal(calls,3);
    assert.equal(sockets.length,0);
});

test("E13 records browser captures and isolates samples after seeking",async()=>{
    const {context,elements,tick}=await demo({predict:async ()=>({
        decision:"review",boxes:[],background_risk:.9,alert_score_threshold:.69,device:"wasm",elapsed_ms:2
    })});
    const bench=context.window.e13=require("../../src/web/browser/e13.js").createBench(()=>performance.now(),()=>{});
    const {player}=elements;
    player.onloadeddata();
    await new Promise(resolve=>setImmediate(resolve));
    player.currentTime=1.2;
    await tick();
    player.currentTime=7;
    player.onseeking();
    await player.onseeked();
    const {samples}=bench.snapshot();
    assert.deepEqual(samples.map(s=>[s.source_s,s.segment]),[[0,0],[1.2,0],[7,1]]);
    assert.ok(samples.every(s=>s.device==="wasm" && s.processing_ms>=0));
});

test("E14 waits for frame zero before enabling playback or seeking",async()=>{
    let release;
    const {elements}=await demo({predict:()=>new Promise(resolve=>{release=resolve;})});
    const {player,play,seek,firstFrame}=elements;
    player.onloadeddata();
    await new Promise(resolve=>setImmediate(resolve));
    assert.ok(play.disabled && seek.disabled && player.paused && !firstFrame.hidden);
    release({decision:"review",boxes:[],background_risk:.9,alert_score_threshold:.69,device:"wasm",elapsed_ms:2});
    await new Promise(resolve=>setImmediate(resolve));
    assert.ok(!play.disabled && !seek.disabled && !player.paused && firstFrame.hidden);
});

test("continuous playback, pause, seek, stale response rejection and stop", async ()=>{
    const {elements,context,run,predict,tick} = await demo();
    const {player,scene,play,seek,stop,status} = elements;
    assert.equal(player.src,"/api/clip/demo%201.mp4");
    player.onloadeddata();
    await new Promise(resolve=>setImmediate(resolve));
    assert.equal(run("image.width"),1280);
    assert.equal(status.textContent,"Cảnh báo ban đầu");
    assert.equal(player.paused,false);
    player.currentTime=1.1;
    await tick();
    assert.equal(status.textContent,"Cảnh báo lặp lại");
    play.onclick();
    assert.equal(player.paused,true);
    await tick();
    assert.equal(run("historyRows.length"),2);
    play.onclick();
    let release;
    context.fetch = ()=>new Promise(resolve=>{release=resolve;});
    player.currentTime=2.2;
    const pending = tick();
    await new Promise(resolve=>setImmediate(resolve));
    player.currentTime=2.5;
    await tick();
    assert.equal(scene.hidden,true);
    seek.value="4";
    seek.onchange();
    player.onseeking();
    release(await predict());
    await pending;
    assert.equal(run("current"),null);
    context.fetch=predict;
    await player.onseeked();
    assert.equal(run("current.sample_s"),4);
    assert.equal(run("current.alert_level"),"initial");
    assert.equal(run("historyRows.length"),3);
    stop.onclick();
    assert.equal(player.hidden,true);
    assert.equal(scene.hidden,false);
});

test("unreadable video switches to sampled playback on the same clip", async ()=>{
    const {elements,sockets} = await demo();
    elements.player.onerror();
    assert.equal(elements.player.hidden,true);
    assert.equal(sockets.length,1);
    assert.match(elements.hint.textContent,/OpenCV/);
    assert.equal(elements.filename.textContent,"demo 1.mp4");
});
