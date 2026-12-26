"use strict";

// E12 observes E8/E11b decisions. The cooldown is independent of video position.
class AlertEpisodes {
    constructor() {
        this.newSource();
    }
    newSource() {
        this.lastNotification=-Infinity;
        this.reset();
    }
    reset() {
        this.previous=null;
        this.active=false;
        this.repeated=false;
        this.quiet=0;
    }
    observe(result,now) {
        const t=result.sample_s;
        if (t==null || (this.previous!==null && (t<=this.previous || t-this.previous>2))) this.reset();
        this.previous=t;
        if (result.decision!=="alert") {
            if (++this.quiet>=3) this.reset();
            return null;
        }
        this.quiet=0;
        const fresh=!this.active;
        this.active=true;
        if (result.alert_level==="repeated" && !this.repeated) {
            this.repeated=true;
            const notify=now-this.lastNotification>=30000;
            if (notify) this.lastNotification=now;
            return {fresh,level:"repeated",notify};
        }
        return fresh ? {fresh,level:t==null?"image":"initial",notify:false} : null;
    }
}

function eventCaption(event) {
    const percent=value=>(value*100).toFixed(1).replace(".",",")+"%";
    const lines=[event.demo?"Canh Rừng · Diễn tập":"Canh Rừng · Cần xác minh",
        event.origin+" · "+new Date(event.timestamp).toLocaleString("vi-VN")];
    if (event.sample) lines.push("Mẫu "+event.sample);
    lines.push("Điểm cảnh báo "+percent(event.score));
    if (!event.boxes.length) lines.push("Không có hộp đạt ngưỡng hiển thị 25%.");
    for (const box of event.boxes.slice(0,4)) {
        lines.push([box.class==="fire"?"Lửa":"Khói","tin cậy "+percent(box.confidence),
            "bất định "+percent(box.beta_u),"rủi ro sai "+percent(box.fp_risk)].join(" · "));
    }
    if (event.boxes.length>4) lines.push("Và "+(event.boxes.length-4)+" hộp khác.");
    return lines.join("\n");
}

// Only opted-in events enter IndexedDB. One transaction trims and updates the history.
function openAlarmStore() {
    return new Promise((resolve,reject)=>{
        const request=indexedDB.open("canh-rung-events",1);
        request.onupgradeneeded=()=>request.result.createObjectStore("events",{keyPath:"id"});
        request.onerror=()=>reject(request.error);
        request.onblocked=()=>reject(Error("Storage blocked"));
        request.onsuccess=()=>resolve(request.result);
    });
}

function savedEvents(db,operation,event) {
    return new Promise((resolve,reject)=>{
        const tx=db.transaction("events",operation==="read"?"readonly":"readwrite");
        const store=tx.objectStore("events");
        if (operation==="clear") store.clear();
        if (operation==="save") store.put(event);
        const request=store.getAll();
        let items=[];
        request.onsuccess=()=>{
            items=request.result.sort((a,b)=>b.started-a.started);
            if (operation==="save") for (const item of items.slice(30)) store.delete(item.id);
        };
        tx.oncomplete=()=>resolve(items.slice(0,30));
        tx.onabort=()=>reject(tx.error);
    });
}

const deliveryLabels={
    cancelled:"Đã hủy tin chờ", expired:"Tin đã quá thời gian chờ", queued:"Đang chờ gửi Telegram",
    simulation_only:"Mô phỏng", sent:"Đã gửi Telegram", sent_photo:"Đã gửi Telegram kèm ảnh",
    limited:"Đã chặn gửi trùng hoặc đang chờ 30 giây", rejected:"Telegram từ chối. Kiểm tra bot và quyền gửi",
    unknown:"Chưa xác nhận được kết quả. Kiểm tra Telegram", unauthorized:"Mã vận hành không hợp lệ",
    unconfigured:"Chưa cấu hình bot trên Cloudflare", storage:"Lỗi chống trùng. Đã dừng gửi",
    invalid:"Dữ liệu không hợp lệ", size:"Ảnh quá lớn", failed:"Không gửi được thông báo"
};

// Only live, opted-in events can wait. Timers and consent never survive a reload.
class TelegramQueue {
    constructor(update) {
        this.update=update;
        this.pending=new Map();
        this.version=0;
        this.next=0;
    }
    cancel() {
        this.version++;
        for (const done of [...this.pending.values()]) done(false);
    }
    display() {
        const seconds=Math.max(0,Math.ceil((this.next-Date.now())/1000));
        this.update(this.pending.size,seconds);
    }
    wait(id,deadline) {
        return new Promise(resolve=>{
            const finish=allowed=>{
                clearInterval(timer);
                this.pending.delete(id);
                this.display();
                resolve(allowed);
            };
            const timer=setInterval(()=>{
                if (Date.now()>=Math.min(this.next,deadline)) finish(true);
                else this.display();
            },500);
            this.pending.set(id,finish);
            this.display();
        });
    }
    async deliver(event,version,allowed,send,queued) {
        const deadline=event.timestamp+60000;
        let retried=false,deferred=false;
        while (version===this.version && allowed()) {
            if (Date.now()>=deadline) return "expired";
            if (Date.now()<this.next) {
                deferred=true;
                queued();
                if (!await this.wait(event.id,deadline)) return "cancelled";
                continue;
            }
            // Claim a slot synchronously, even when several timers wake together.
            this.next=Date.now()+30000;
            const result=await send(deferred);
            if (retried || result.code!=="limited" || !Number.isInteger(result.retryAfter) ||
                result.retryAfter<1 || result.retryAfter>30) return result.code;
            retried=true;
            this.next=Date.now()+result.retryAfter*1000+250;
        }
        return "cancelled";
    }
}

function mountTelegram(byId) {
    const info=byId("botInfo"), login=byId("botLogin"), controls=byId("botControls");
    const key=byId("operatorKey"), auto=byId("botAuto"), photo=byId("botPhoto");
    const connect=byId("connectBot"), test=byId("botTest");
    const status=message=>{ byId("botStatus").textContent=message; };
    const available=window.location?.origin==="https://canh-rung.pages.dev";
    const queue=new TelegramQueue((count,seconds)=>{
        byId("outbox").hidden=!count;
        byId("outboxText").textContent=count+" tin chờ · Lượt gửi tiếp theo sau khoảng "+seconds+" giây. Giữ thẻ mở.";
    });
    byId("cancelQueue").onclick=()=>queue.cancel();
    let session=null, photoVersion=0;
    async function request(code,event,jpeg) {
        try {
            const body=new FormData();
            body.set("event",JSON.stringify(event));
            if (jpeg) body.set("photo",jpeg,"canh-rung.jpg");
            const response=await fetch("/api/telegram",{method:"POST",body,redirect:"error",
                headers:{Authorization:"Bearer "+code},signal:AbortSignal.timeout(15000)});
            const result=await response.json();
            if (response.ok && ["ready","sent","sent_photo"].includes(result.code)) return result;
            if (response.status===429 && result.code==="limited") return result;
            return {code:!response.ok && Object.hasOwn(deliveryLabels,result.code) ? result.code : "failed"};
        } catch { return {code:"unknown"}; }
    }
    function update() {
        const live=session && auto.checked;
        info.textContent=live ? (photo.checked?"Telegram · Gửi kèm ảnh":"Telegram · Gửi chữ") :
            session?"Telegram · Đã kết nối":"Telegram · Mô phỏng";
        info.className=live?"live":"";
        photo.disabled=!live;
        if (!live) photo.checked=false;
        login.hidden=!available || !!session;
        controls.hidden=!session;
    }
    function disconnect() {
        queue.cancel();
        session=null;
        auto.checked=false;
        key.value="";
        update();
        status("Mô phỏng trên thiết bị. Không tự động gửi tin hoặc ảnh.");
    }
    disconnect();
    window.addEventListener?.("pagehide",disconnect);
    byId("botDialog").onclose=()=>{ key.value=""; };
    byId("botInfo").onclick=async()=>{
        byId("botDialog").showModal();
        if (!available || session) return;
        login.hidden=true;
        status("Đang kiểm tra cấu hình…");
        try {
            const res=await fetch("/api/telegram",{method:"POST",redirect:"error",signal:AbortSignal.timeout(6000)});
            if (session) return;
            const {code}=await res.json();
            login.hidden=code!=="unauthorized";
            status(!login.hidden?"Mô phỏng trên thiết bị. Chỉ người vận hành mới được bật gửi thật.":
                code==="unconfigured"?"Đang mô phỏng. Quản trị viên chưa cấu hình bot trên Cloudflare.":
                "Chưa kết nối được máy chủ. Đang mô phỏng.");
        } catch { status("Chưa kết nối được máy chủ. Đang mô phỏng."); }
    };
    byId("disconnectBot").onclick=disconnect;
    auto.onchange=photo.onchange=()=>{
        if (!auto.checked) queue.cancel();
        if (!photo.checked) photoVersion++;
        update();
        status(auto.checked?"Đang bật gửi thật cho video và webcam.":"Đã tắt gửi tự động.");
    };
    connect.onclick=async()=>{
        const code=key.value.trim();
        key.value="";
        if (!/^cr_[\w-]{43}$/.test(code)) return status("Cần mã vận hành bắt đầu bằng cr_. Không nhập token bot.");
        connect.disabled=true;
        status("Đang kiểm tra mã vận hành…");
        const result=await request(code,{kind:"verify"});
        connect.disabled=false;
        if (result.code!=="ready") return status(deliveryLabels[result.code]+".");
        session={code};
        byId("botRecipient").textContent="Nơi nhận · "+result.recipient;
        status("Đã xác thực. Gửi tự động đang tắt.");
        update();
    };
    test.onclick=async()=>{
        const owner=session;
        if (!owner || !confirm("Gửi một tin thử thật đến nơi nhận hiển thị trên Telegram?")) return;
        test.disabled=true;
        status("Đang gửi tin thử…");
        const complete=window.e13?.beginRequest("test",false);
        const result=await request(owner.code,{kind:"test",id:crypto.randomUUID()});
        if (result.code==="sent") queue.next=Date.now()+30000;
        complete?.(result.code);
        test.disabled=false;
        if (owner===session) status(deliveryLabels[result.code]+".");
    };
    // Snapshot consent at detection and check it again after asynchronous JPEG encoding.
    function prepare(){
        if (!session || !auto.checked) return null;
        const owner=session, includePhoto=photo.checked, consent=photoVersion, version=queue.version;
        return (event,measurement,queued)=>{
            const boxes=event.boxes.slice(0,4).map(({class:label,confidence,beta_u,fp_risk})=>
                ({class:label,confidence,beta_u,fp_risk}));
            return queue.deliver(event,version,()=>session===owner && auto.checked,async deferred=>{
                const jpeg=includePhoto && consent===photoVersion && photo.checked && event.photo;
                const complete=window.e13?.beginRequest("alert",!!jpeg,measurement);
                const result=await request(owner.code,{kind:"alert",id:event.id,origin:event.origin,
                    score:event.score,boxes,sharePhoto:!!jpeg,deferred},jpeg);
                complete?.(result.code);
                if (result.code==="unauthorized" && session===owner) disconnect();
                return result;
            },queued);
        };
    }
    prepare.cancel=()=>queue.cancel();
    return prepare;
}

function mountAlarms() {
    const byId=id=>document.getElementById(id);
    const prepareSend=mountTelegram(byId);
    const episodes=new AlertEpisodes();
    const origins={video:"Video",webcam:"Webcam",rtsp:"Camera RTSP",image:"Ảnh"};
    const levels={initial:"Cảnh báo ban đầu",repeated:"Cảnh báo lặp lại",image:"Cảnh báo từ ảnh"};
    const list=byId("eventList"), dialog=byId("eventDialog"), keep=byId("keepEvents");
    const hint=msg=>{ byId("alarmHint").textContent=msg; };
    const storage=msg=>{ byId("storageInfo").textContent=msg; };
    let records=[], current=null, db=null, audio=null, detailURL=null, urls=[], epoch=0;
    let writes=Promise.resolve();
    const sound=byId("soundOn");
    keep.checked=sound.checked=false;
    keep.disabled=true;

    async function chime() {
        if (!sound.checked) return;
        try {
            audio ??= new AudioContext();
            await audio.resume();
            if (!sound.checked) return;
            // Short attention signal with smooth edges, no audio files or external requests.
            for (const delay of [0,.28]) {
                const tone=audio.createOscillator(), gain=audio.createGain();
                const start=audio.currentTime+delay;
                tone.frequency.value=840;
                gain.gain.setValueAtTime(0,start);
                gain.gain.linearRampToValueAtTime(.075,start+.015);
                gain.gain.linearRampToValueAtTime(0,start+.2);
                tone.connect(gain).connect(audio.destination);
                tone.start(start);
                tone.stop(start+.21);
            }
        } catch {
            sound.checked=false;
            hint("Thiết bị chưa cho phép âm thanh. Cảnh báo hình ảnh vẫn hoạt động.");
        }
    }
    sound.onchange=()=>{
        if (sound.checked) { hint("Đã bật âm báo. Đang phát thử."); chime(); }
        else { hint("Đã tắt âm báo."); audio?.suspend().catch(()=>{}); }
    };
    function save(blob,name) {
        const link=document.createElement("a");
        link.href=URL.createObjectURL(blob);
        link.download=name;
        link.click();
        setTimeout(()=>URL.revokeObjectURL(link.href),1000);
    }
    function show(event) {
        const photo=byId("eventPhoto"), download=byId("downloadEvent");
        byId("eventSource").textContent=event.source;
        byId("eventTitle").textContent=event.demo?"Thử cảnh báo":levels[event.level];
        photo.hidden=download.hidden=!event.photo;
        if (event.photo) {
            detailURL=URL.createObjectURL(event.photo);
            photo.src=detailURL;
            download.onclick=()=>save(event.photo,"CanhRung-"+event.timestamp+".jpg");
        }
        byId("previewKind").textContent=event.notify?"Telegram · Chi tiết":"Chi tiết nhận diện";
        byId("previewText").textContent=eventCaption(event);
        byId("eventNotice").textContent=event.demo?"Số liệu minh họa. Không lưu sự kiện hoặc gửi tin nhắn.":
            event.notify?deliveryLabels[event.delivery || "simulation_only"]+".":
            event.level==="repeated"?"Đã gộp thông báo trong thời gian chờ 30 giây.":
            "Chỉ cảnh báo lặp lại mới tạo thông báo.";
        dialog.showModal();
    }
    dialog.onclose=()=>{
        if (detailURL) URL.revokeObjectURL(detailURL);
        detailURL=null;
        byId("eventPhoto").removeAttribute("src");
        byId("downloadEvent").onclick=null;
    };
    byId("closeEvent").onclick=()=>dialog.close();
    byId("closeBot").onclick=()=>byId("botDialog").close();
    byId("tryAlarm").onclick=()=>{
        chime();
        show({demo:true,origin:"Mô phỏng",source:"Tình huống minh họa · Hai mẫu báo trong ba mẫu",
            timestamp:Date.now(),notify:true,score:.87,boxes:[{class:"smoke",confidence:.82,beta_u:.04,fp_risk:.12}]});
    };
    function render() {
        for (const url of urls) URL.revokeObjectURL(url);
        urls=[];
        list.replaceChildren();
        byId("eventCount").textContent=records.length;
        byId("exportEvents").disabled=!records.length;
        byId("clearEvents").disabled=!records.length;
        for (const event of records) {
            const button=document.createElement("button");
            button.className=event.level;
            button.disabled=event.pending;
            if (event.photo) {
                const thumb=document.createElement("img");
                thumb.alt="";
                thumb.src=URL.createObjectURL(event.photo);
                urls.push(thumb.src);
                button.append(thumb);
            }
            const info=document.createElement("span"), title=document.createElement("strong");
            title.textContent=levels[event.level]+(event.notify?" · "+(event.pending && !event.delivery?"Đang xử lý":
                deliveryLabels[event.delivery || "simulation_only"]):"");
            const source=document.createElement("small");
            source.textContent=[event.source,event.sample,event.persisted?"Đã lưu":""].filter(Boolean).join(" · ");
            const time=document.createElement("time");
            time.textContent=new Date(event.timestamp).toLocaleString("vi-VN");
            info.append(title,source);
            button.append(info,time);
            button.onclick=()=>show(event);
            list.append(button);
        }
    }
    byId("exportEvents").onclick=()=>{
        const entries=records.map(({photo,pending,...rest})=>({...rest,has_photo:!!photo,
            delivery:pending?"pending":rest.delivery || (rest.notify?"simulation_only":"none")}));
        save(new Blob([JSON.stringify(entries,null,2)],{type:"application/json"}),"E12-su-kien.json");
    };
    keep.onchange=()=>storage(keep.checked?"Lưu tối đa 30 sự kiện mới kèm ảnh trong trình duyệt này.":
        "Đã ngừng lưu mới. Bản đã lưu vẫn còn trên thiết bị.");
    function queue(operation,event) {
        const version=epoch;
        writes=writes.then(async ()=>{
            if (version!==epoch) return;
            await savedEvents(db,operation,event);
            if (version!==epoch) return;
            if (event) { event.persisted=true; render(); }
            else storage("Đã xóa lịch sử trên thiết bị.");
        }).catch(()=>{
            keep.checked=false;
            storage(operation==="clear"?"Chưa xóa được dữ liệu trên thiết bị.":"Không lưu được ảnh. Đang dùng bộ nhớ tạm.");
        });
    }
    byId("clearEvents").onclick=()=>{
        if (!confirm("Xóa các sự kiện trong thẻ này và toàn bộ lịch sử Canh Rừng đã lưu trên trình duyệt này?")) return;
        prepareSend.cancel();
        epoch++;
        records=[];
        current=null;
        hint("Đã xóa sự kiện trong thẻ này.");
        if (db) queue("clear");
        render();
    };
    openAlarmStore().then(async database=>{
        const version=epoch;
        db=database;
        const prior=await savedEvents(db,"read");
        if (version===epoch) {
            records=[...records,...prior.map(e=>({...e,persisted:true}))].slice(0,30);
            if (prior.length) storage("Đã nạp lịch sử trên thiết bị. Chưa bật lưu mới.");
        }
        keep.disabled=false;
        render();
    }).catch(()=>storage("Không có bộ nhớ lâu dài. Lịch sử chỉ tồn tại trong thẻ này."));

    function observe(result,mode,paint,measurement) {
        const action=episodes.observe(result,performance.now());
        if (!action || (!action.fresh && !current)) return;
        const now=Date.now();
        const event={
            id:action.fresh?crypto.randomUUID():current.id,
            started:action.fresh?now:current.started,
            timestamp:now,origin:origins[mode],source:result.source,sample:result.time,
            level:action.level,notify:action.notify,score:1-result.background_risk,
            boxes:result.boxes,photo:null,pending:true,persisted:false
        };
        current=event;
        records=[event,...records.filter(e=>e.id!==event.id)].slice(0,30);
        const send=action.notify && prepareSend();
        window.e13?.episode(measurement,action,!!send);
        if (action.notify) {
            hint(send?"Đang gửi cảnh báo Telegram…":"Đã tạo bản xem trước Telegram. Chọn sự kiện để xem ảnh.");
            chime();
        } else if (action.level==="repeated") hint("Đã ghi nhận sự kiện. Đang trong thời gian chờ 30 giây.");
        else hint("Đã ghi nhận cảnh báo. Chọn sự kiện để xem chi tiết.");
        render();
        const persist=keep.checked && db;
        const canvas=document.createElement("canvas");
        async function finish(photo) {
            if (!records.includes(event)) {
                if (send) window.e13?.finish(measurement,"cancelled");
                return;
            }
            event.photo=photo;
            event.delivery=send ? await send(event,measurement,()=>{
                event.delivery="queued";
                window.e13?.finish(measurement,"queued");
                hint("Đã lưu tin chờ trong thẻ. Bạn có thể hủy trước khi gửi.");
                render();
            }) : action.notify?"simulation_only":"none";
            if (send) window.e13?.finish(measurement,event.delivery);
            if (!records.includes(event)) return;
            event.pending=false;
            if (send) hint(deliveryLabels[event.delivery]+".");
            else if (!photo) hint("Đã ghi nhận sự kiện nhưng không tạo được ảnh minh chứng.");
            render();
            if (persist) queue("save",event);
        }
        try {
            paint(canvas);
            canvas.toBlob(finish,"image/jpeg",.85);
        } catch { finish(null); }
    }
    return {
        reset(){ episodes.reset(); current=null; },
        newSource(){ episodes.newSource(); current=null; },
        observe(...args) {
            try { observe(...args); }
            catch { hint("Không tạo được sự kiện. Kết quả nhận diện vẫn hiển thị."); }
        }
    };
}

if (typeof module!=="undefined") module.exports={AlertEpisodes,eventCaption,TelegramQueue};
else window.alertCenter=mountAlarms();
