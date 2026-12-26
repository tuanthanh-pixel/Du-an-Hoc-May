"use strict";

// Both the viewer and the optional local validation page submit one frame at a time.
window.browserAI = (()=>{
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d",{willReadFrequently:true});
    const badge = (message,state="loading")=>{
        const label=document.getElementById("local");
        label.textContent=message;
        label.className="local "+state;
        const panel=document.getElementById("engine");
        if (panel && panel!==label) {
            panel.className=state;
            const loading=state==="loading";
            document.getElementById("prepareAI").hidden=loading || state==="ready";
            document.getElementById("engineText").textContent=loading ? message+"…" :
                state==="ready" ? "Mô hình đã sẵn sàng trên thiết bị." : "Chưa thể tải AI. Kiểm tra mạng rồi thử lại.";
        }
    };
    const gpu = new URLSearchParams(location.search).get("device")!=="wasm";
    let worker, busy=false, useGPU=gpu, preparing, ready=false;
    function request(bitmap) {
        const data={gpu:useGPU,prepare:!bitmap};
        if (bitmap) {
            canvas.width=data.width=bitmap.width;
            canvas.height=data.height=bitmap.height;
            ctx.drawImage(bitmap,0,0);
            data.pixels=ctx.getImageData(0,0,data.width,data.height).data;
        }
        worker ??= new Worker("/worker.mjs",{type:"module"});
        return new Promise((resolve,reject)=>{
            const timeout=setTimeout(()=>reject(Error("Quá thời gian chờ mô hình.")),90000);
            worker.onmessage = ({data})=>{
                if (data.status) return badge(data.status);
                clearTimeout(timeout);
                if (data.error) reject(Error(data.error));
                else resolve(data.result);
            };
            worker.onerror = ()=>{
                clearTimeout(timeout);
                reject(Error("Không khởi động được bộ xử lý AI. Kiểm tra trình duyệt và tệp WASM."));
            };
            worker.postMessage(data,bitmap?[data.pixels.buffer]:[]);
        });
    }
    async function run(bitmap) {
        try {
            let result;
            try { result=await request(bitmap); }
            catch (e) {
                if (!useGPU || !navigator.gpu) throw e;
                worker?.terminate();
                worker=null;
                useGPU=false;
                result=await request(bitmap);
            }
            ready=true;
            badge("AI · "+(result.device==="webgpu" ? "WebGPU" : "WASM"),"ready");
            return result;
        } catch (error) {
            worker?.terminate();
            worker=null;
            ready=false;
            badge("Chưa sẵn sàng","error");
            throw error;
        }
    }
    // The worker has a single message handler. Share one setup between picker and prediction.
    function prepare() {
        if (ready || busy) return;
        if (!preparing) {
            const started=performance.now();
            badge("Đang chuẩn bị AI");
            preparing=run(null).then(result=>{
                window.e13?.prepared(result.device,performance.now()-started);
            }).catch(()=>null).finally(()=>{ preparing=null; });
        }
        return preparing;
    }
    async function predict(bitmap) {
        if (busy) throw Error("Đang xử lý mẫu trước.");
        if (bitmap.width*bitmap.height>4096**2) throw Error("Chọn ảnh không quá 16 megapixel.");
        busy=true;
        try {
            if (preparing) await preparing;
            return await run(bitmap);
        } finally { busy=false; }
    }
    // Use the same decoded RGB values as cv2.imread, independent of the display profile.
    const decodeOptions=Object.freeze({colorSpaceConversion:"none"});
    const decodeImage=blob=>createImageBitmap(blob,decodeOptions);
    return {predict,prepare,decodeImage,decodeOptions};
})();
