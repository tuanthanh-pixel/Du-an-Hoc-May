import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {DatabaseSync} from "node:sqlite";
import {test} from "node:test";
import {onRequest} from "../../functions/api/telegram.js";

const origin="https://canh-rung.pages.dev";
const code="cr_"+"a".repeat(43);
const alert=()=>({kind:"alert",origin:"Video",score:.91,id:crypto.randomUUID(),
    boxes:[{class:"smoke",confidence:.81,beta_u:.15,fp_risk:.18}]});

function fixture(t) {
    const db=new DatabaseSync(":memory:");
    db.exec(readFileSync("src/web/schema.sql","utf8"));
    t.after(()=>db.close());
    const env={TELEGRAM_BOT_TOKEN:"dummy",OPERATOR_KEY:code,TELEGRAM_CHAT_ID:"-123",
        ALERTS:{prepare(sql){
            const stmt=db.prepare(sql);
            const bind=(...values)=>({run:()=>({meta:stmt.run(...values)}),first:()=>stmt.get(...values)});
            return {bind,...bind()};
        }}};
    const calls=[];
    t.mock.method(globalThis,"fetch",async (url,{body})=>{
        calls.push({url,body});
        return Response.json({ok:true});
    });
    function send(event,{photo,key=code,site=origin}={}) {
        const body=new FormData();
        body.set("event",JSON.stringify(event));
        if (photo) body.set("photo",photo);
        const request=new Request(origin+"/api/telegram",{method:"POST",body,headers:{
            Origin:site,Authorization:"Bearer "+key,"Content-Length":"1024"}});
        return onRequest({request,env});
    }
    return {db,env,send,calls};
}

test("reject missing setup, cross-origin, bad credentials and invalid input before contacting Telegram",async t=>{
    const {env,send,calls}=fixture(t);
    assert.equal((await send(alert(),{site:"https://example.com"})).status,403);
    assert.equal((await send(alert(),{key:"bad"})).status,401);
    assert.equal((await send({...alert(),score:5})).status,400);
    assert.equal((await send({...alert(),origin:"image"})).status,400);
    assert.equal((await send({kind:"verify"})).status,200);
    delete env.TELEGRAM_BOT_TOKEN;
    assert.equal((await send(alert())).status,503);
    assert.equal(calls.length,0);
});

test("atomic reservation blocks simultaneous sends, replays and duplicate test attempts",async t=>{
    const {db,send,calls}=fixture(t);
    const event={...alert(),chat_id:"999",text:"private.mp4"};
    const responses=await Promise.all([send(event),send(event)]);
    assert.deepEqual(responses.map(x=>x.status).sort(),[200,429]);
    const limited=await send(alert());
    assert.equal(limited.status,429);
    const {retryAfter}=await limited.json();
    assert.ok(retryAfter>0 && retryAfter<=30);
    assert.equal(calls[0].body.get("chat_id"),"-123");
    assert.match(calls[0].body.get("text"),/Khói.*81,0%.*15,0%.*18,0%/);
    assert.doesNotMatch(calls[0].body.get("text"),/private/);
    db.exec("UPDATE alert_attempts SET attempted_at=unixepoch()-31");
    const duplicate=await send(event);
    assert.equal(duplicate.status,429);
    assert.deepEqual(await duplicate.json(),{code:"limited"});
    assert.equal((await send({kind:"test",id:crypto.randomUUID()})).status,200);
    assert.match(calls[1].body.get("text"),/tin thử/);
    assert.equal(calls.length,2);
});

test("only accept a JPEG with explicit consent for an alert",async t=>{
    const {send,calls}=fixture(t);
    const photo=new Blob([Uint8Array.of(255,216,255,217)],{type:"image/jpeg"});
    const event={...alert(),sharePhoto:true};
    assert.equal((await send(alert(),{photo})).status,400);
    assert.equal((await send({...event,kind:"test"},{photo})).status,400);
    assert.equal((await send(event,{photo:new Blob(["fake"],{type:"image/jpeg"})})).status,400);
    assert.equal((await (await send(event,{photo})).json()).code,"sent_photo");
    assert.equal(calls.length,1);
    assert.match(calls[0].url,/sendPhoto$/);
    assert.equal(calls[0].body.get("photo").name,"canh-rung.jpg");
});

test("do not echo Telegram details or retry uncertain deliveries",async t=>{
    const {send}=fixture(t);
    fetch.mock.mockImplementation(async()=>{throw Error("sensitive");});
    assert.deepEqual(await (await send(alert())).json(),{code:"unknown"});
    assert.equal((await send(alert())).status,429);
    assert.equal(fetch.mock.callCount(),1);
});
