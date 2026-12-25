import {createDetector} from "./runtime.mjs";

let detector;
const status = message=>self.postMessage({status:message});

async function start(gpu) {
    status("Đang tải mô hình");
    const [config, weights] = await Promise.all([fetch("./config.json"), fetch("./e1_beta.onnx")]);
    if (!config.ok || !weights.ok) throw Error("Không tải được mô hình E11d.");
    return createDetector(new Uint8Array(await weights.arrayBuffer()),await config.json(),gpu,status);
}

self.onmessage = async ({data})=>{
    try {
        detector ??= await start(data.gpu);
        const result = await detector.predict(data.pixels,data.width,data.height);
        self.postMessage({result});
    } catch (error) {
        self.postMessage({error:error.message || "Không thể phân tích trên thiết bị này."});
    }
};
