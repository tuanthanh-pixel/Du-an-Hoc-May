import {test} from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import {decide, letterbox, nms} from "../../src/web/browser/detector.mjs";
import {compare, summary} from "../../src/web/browser/compare.mjs";
import vm from "node:vm";

const read = name=>fs.readFileSync(name,"utf8");
const shape = {width:640,height:640,left:0,top:0,scale:1};
function dense(rows) {
    const data=new Float32Array(10*8400);
    rows.forEach((row,i)=>row.forEach((value,c)=>{ data[c*8400+i]=value; }));
    return data;
}

test("letterbox preserves RGB planes, padding and ties-to-even resizing",()=>{
    const pixels=new Uint8Array([240,20,30,255,40,80,100,255]);
    const {data,top,left}=letterbox(pixels,2,1);
    assert.equal(top,160);
    assert.equal(left,0);
    const sample = index=>Math.round(255*data[index]);
    assert.equal(sample(0),114);
    assert.equal(sample(160*640),240);
    assert.equal(sample(640*640+160*640),20);
    assert.equal(sample(2*640*640+160*640+639),100);
    assert.equal(letterbox(new Uint8Array(1280*5*4),1280,5).top,319);
    assert.throws(()=>letterbox(pixels,1,3));
});

const entries = [
    [320,320,100,100,.81,.09,.015,.2,.45,.02],
    [321,321,100,100,.54,.04,.02,.35,.4,.04],
    [322,320,90,90,.2,.64,.08,.023,.06,.5],
    [360,320,100,100,.2,.03,.04,.6,.1,.2],
    [50,70,40,55,.003,.007,.01,.4,.15,.12]
];

test("class-aware NMS keeps both classes, low-score neighbors and class-specific u",()=>{
    const rows=nms(dense(entries));
    assert.deepEqual(rows.map(r=>r.cls),[0,1,0,1]);
    assert.equal(rows[1].u,Math.fround(.023));
    assert.equal(nms(dense([[1,1,2,2,.001,0,.1,.1]])).length,0);
    assert.throws(()=>nms(new Float32Array(6*8400)));
    assert.throws(()=>nms(dense([[10,20,5,5,.9,0,NaN,.1]])));
});

test("E8 candidates and visible boxes are distinct",()=>{
    const image={coef:Array(7).fill(0),intercept:2};
    const config={e8:{...image,thresholds:{"0.9":.7},display:.25},e7b:{image,coef:Array(22).fill(0),intercept:0}};
    const run=conf=>decide(dense([[5,5,16,16,conf,0,.05,.1]]),shape,config);
    assert.equal(run(.009).decision,"no_candidate");
    assert.equal(run(.01).alert_without_visible_box,true);
    assert.deepEqual(run(.25).boxes[0].xyxy,[0,0,13,13]);
    config.e8.intercept=-2;
    assert.equal(run(.4).decision,"review");
});

const configFile="runs/e11d/site/config.json";
test("E8 and E7b match predict_frame on synthetic dense predictions",
    {skip:!fs.existsSync(configFile)},()=>{
    const result=decide(dense(entries),shape,JSON.parse(read(configFile)));
    assert.equal(result.decision,"alert");
    assert.ok(Math.abs(result.background_risk-.0012539849942094783)<1e-6);
    assert.ok(Math.abs(result.boxes[0].fp_risk-.19468671257181513)<1e-6);
    assert.ok(Math.abs(result.boxes[1].fp_risk-.15002518633573336)<1e-6);
});

test("validation catches missing boxes and threshold crossings",()=>{
    const pt={decision:"alert",boxes:[{class:"smoke"}],background_risk:.3};
    const actual={decision:"review",boxes:[],background_risk:.30001,device:"wasm",elapsed_ms:75};
    const diff=compare(pt,actual,{background_risk:.001});
    assert.deepEqual(diff.issues,["decision","box_count"]);
    assert.equal(summary([{actual,...diff}]).decisions_matched,0);
});

test("median handles even, odd and cancelled runs",()=>{
    const row=ms=>({actual:{device:"webgpu",elapsed_ms:ms},issues:[]});
    assert.equal(summary([]).median_ms,null);
    assert.equal(summary([100,60,62,50].map(row)).median_ms,61);
    assert.equal(summary([100,60,50].map(row)).median_ms,60);
});

test("still images ignore display profiles and record the actual decode options",async()=>{
    const input={type:"image/jpeg"};
    const ctx=vm.createContext({
        window:{}, location:{search:""}, URLSearchParams,
        document:{createElement:()=>({getContext:()=>({})})},
        createImageBitmap:(blob,options)=>({blob,options})
    });
    vm.runInContext(read("src/web/browser/client.js"),ctx);
    const {blob,options}=await ctx.window.browserAI.decodeImage(input);
    assert.equal(blob,input);
    assert.equal(options.colorSpaceConversion,"none");
    assert.equal(options,ctx.window.browserAI.decodeOptions);
});

test("worker transfer, GPU failure fallback and retry on the same image",async()=>{
    const workers=[], badge={};
    const ctx=vm.createContext({
        window:{}, location:{search:""}, navigator:{gpu:{}}, URLSearchParams, setTimeout, clearTimeout,
        document:{getElementById:()=>badge,createElement:()=>({getContext:()=>({
            drawImage(){}, getImageData:()=>({data:new Uint8ClampedArray(4)})
        })})},
        Worker:class {
            postMessage(data,transfer) {
                assert.equal(transfer[0],data.pixels.buffer);
                workers.push(data.gpu);
                this.onmessage({data:data.gpu?{error:"GPU error"}:{result:{device:"wasm"}}});
            }
            terminate(){}
        }
    });
    vm.runInContext(read("src/web/browser/client.js"),ctx);
    const result=await ctx.window.browserAI.predict({width:1,height:1});
    assert.equal(result.device,"wasm");
    assert.deepEqual(workers,[true,false]);
    await assert.rejects(ctx.window.browserAI.predict({width:9000,height:9000}));
});
