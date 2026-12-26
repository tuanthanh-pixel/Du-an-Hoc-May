"use strict";

// Passive, opt-in metrics. Never copy a prediction or API response wholesale.
function createBench(clock,refresh) {
    const data={schema:"canh-rung/e13/1",samples:[],requests:[],dropped_samples:0,dropped_requests:0};
    let segment=0, index=0, firstWebcam=null;
    const ms=value=>Math.round(value*100)/100;
    function append(key,row) {
        data[key].push(row);
        if (data[key].length>1800) {
            data[key].shift();
            data["dropped_"+key]++;
        }
        refresh(data);
    }
    return {
        prepared(device,duration) {
            data.preparation={device,elapsed_ms:ms(duration)};
            refresh(data);
        },
        segment() { segment++; firstWebcam=null; },
        sample(result,mode,started) {
            const elapsed=clock()-started;
            if (mode==="webcam") firstWebcam??=result.sample_s;
            const row={
                index:++index,segment,mode,device:result.device,
                source_s:mode==="image"?null:result.sample_s-(firstWebcam??0),
                start_ms:ms(started),worker_ms:ms(result.elapsed_ms),processing_ms:ms(elapsed),
                decision:result.decision,level:result.alert_level??null,notification:"none"
            };
            append("samples",row);
            return row;
        },
        episode(row,action,sending) {
            if (!row || action.level!=="repeated") return;
            row.notification=sending?"encoding":action.notify?"simulation_only":"cooldown";
            refresh(data);
        },
        finish(row,status) {
            if (!row) return;
            row.notification=status;
            refresh(data);
        },
        beginRequest(kind,photo,sample) {
            const start=clock();
            const request={kind,photo,sample:sample?.index??null,status:"pending"};
            append("requests",request);
            return status=>{
                const end=clock();
                request.status=status;
                request.request_ms=ms(end-start);
                if (sample) request.capture_to_response_ms=ms(end-sample.start_ms);
                refresh(data);
            };
        },
        snapshot:()=>data
    };
}

function mountBench() {
    const el=id=>document.getElementById(id);
    const button=el("benchDownload");
    el("bench").hidden=false;
    const bench=createBench(()=>performance.now(),data=>{
        const {samples,requests}=data;
        const last=samples.at(-1);
        const pending=requests.some(r=>r.status==="pending") ||
            samples.some(r=>["encoding","queued"].includes(r.notification));
        const sent=requests.filter(r=>["sent","sent_photo"].includes(r.status)).length;
        const blocked=samples.filter(r=>r.notification==="cooldown").length+
            requests.filter(r=>r.status==="limited").length;
        el("benchCount").textContent=samples.length;
        el("benchLast").textContent=last?Math.round(last.processing_ms)+" ms":"—";
        el("benchSent").textContent=sent+" / "+requests.length;
        el("benchBlocked").textContent=blocked;
        const prep=data.preparation?"Chuẩn bị AI "+(data.preparation.elapsed_ms/1000).toFixed(2)+" giây. ":"";
        el("benchHint").textContent=prep+(pending?"Đang chờ xử lý cảnh báo…":
            "Số tin được API xác nhận / số lần thử gửi, gồm tin thử. Giữ thẻ ở phía trước và tải kết quả trước khi làm mới trang.");
        button.disabled=pending || (!samples.length && !requests.length);
    });
    button.onclick=()=>{
        const url=URL.createObjectURL(new Blob([JSON.stringify(bench.snapshot(),null,2)],{type:"application/json"}));
        const link=document.createElement("a");
        link.href=url;
        link.download="E13_results.json";
        link.click();
        setTimeout(()=>URL.revokeObjectURL(url),1000);
    };
    return bench;
}

if (typeof module!=="undefined") module.exports={createBench};
else if (new URLSearchParams(location.search).get("e13")==="1") window.e13=mountBench();
