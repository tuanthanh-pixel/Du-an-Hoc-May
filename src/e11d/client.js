"use strict";

// Both the viewer and the optional local validation page submit one frame at a time.
window.browserAI = (()=>{
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d",{willReadFrequently:true});
    const badge = message=>{ document.getElementById("local").textContent=message; };
    const gpu = new URLSearchParams(location.search).get("device")!=="wasm";
    let worker, busy=false, useGPU=gpu;
    function request(bitmap) {
        const {width,height} = bitmap;
        canvas.width=width;
        canvas.height=height;
        ctx.drawImage(bitmap,0,0);
        const pixels=ctx.getImageData(0,0,width,height).data;
        worker ??= new Worker("/worker.mjs",{type:"module"});
        return new Promise((resolve,reject)=>{
            const timeout=setTimeout(()=>reject(Error("Quá thời gian chờ mô hình.")),90000);
            worker.onmessage = ({data})=>{
                if (data.status) return badge(data.status+"…");
                clearTimeout(timeout);
                if (data.error) reject(Error(data.error));
                else resolve(data.result);
            };
            worker.onerror = ()=>{
                clearTimeout(timeout);
                reject(Error("Không khởi động được bộ xử lý AI. Kiểm tra trình duyệt và tệp WASM."));
            };
            worker.postMessage({width,height,pixels,gpu:useGPU},[pixels.buffer]);
        });
    }
    async function predict(bitmap) {
        if (busy) throw Error("Đang xử lý mẫu trước.");
        if (bitmap.width*bitmap.height>4096**2) throw Error("Chọn ảnh không quá 16 megapixel.");
        busy=true;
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
            badge("Trình duyệt · "+(result.device==="webgpu" ? "WebGPU" : "WASM"));
            return result;
        } catch (error) {
            worker?.terminate();
            worker=null;
            badge("Chưa sẵn sàng");
            throw error;
        } finally { busy=false; }
    }
    // Use the same decoded RGB values as cv2.imread, independent of the display profile.
    const decodeOptions=Object.freeze({colorSpaceConversion:"none"});
    const decodeImage=blob=>createImageBitmap(blob,decodeOptions);
    return {predict,decodeImage,decodeOptions};
})();
