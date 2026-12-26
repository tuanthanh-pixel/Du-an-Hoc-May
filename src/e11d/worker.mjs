let detector;
const status = message=>self.postMessage({status:message});

async function asset(path) {
    const response=await fetch(path);
    if (!response.ok) throw Error("Không tải được dữ liệu AI. Hãy kiểm tra kết nối.");
    return path.endsWith(".json") ? response.json() : new Uint8Array(await response.arrayBuffer());
}

async function start(gpu) {
    status("Đang tải mô hình và thư viện");
    const [{createDetector},config,weights,wasm]=await Promise.all([
        import("./runtime.mjs"),asset("./config.json"),asset("./e1_beta.onnx"),
        asset("./ort-wasm-simd-threaded.jsep.wasm")
    ]);
    return createDetector(weights,config,gpu,status,wasm);
}

self.onmessage = async ({data})=>{
    try {
        detector ??= await start(data.gpu);
        if (data.prepare) {
            self.postMessage({result:{device:detector.device}});
            return;
        }
        const result = await detector.predict(data.pixels,data.width,data.height);
        self.postMessage({result});
    } catch (error) {
        self.postMessage({error:error.message || "Không thể phân tích trên thiết bị này."});
    }
};
