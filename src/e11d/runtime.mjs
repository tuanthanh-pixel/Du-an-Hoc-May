import * as ort from "./ort.min.mjs";
import {letterbox, decide} from "./detector.mjs";

ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = new URL("./", import.meta.url).href;

export async function createDetector(bytes, config, preferGPU, status=()=>{}, wasm) {
    const hash = await crypto.subtle.digest("SHA-256", bytes);
    const actual = Array.from(new Uint8Array(hash), b=>b.toString(16).padStart(2,"0")).join("");
    if (actual !== config.sha256) throw Error("Mô hình không khớp với phiên bản đã kiểm tra.");
    if (wasm) ort.env.wasm.wasmBinary=wasm;
    let session, device;
    async function load(provider) {
        status(provider==="webgpu" ? "Khởi tạo WebGPU" : "Khởi tạo WASM");
        session = await ort.InferenceSession.create(bytes, {executionProviders:[provider]});
        device = provider;
    }
    if (preferGPU && globalThis.navigator?.gpu) {
        try {
            if (await navigator.gpu.requestAdapter()) await load("webgpu");
        } catch (error) { console.warn("WebGPU",error); }
    }
    if (!session) await load("wasm");
    if (wasm) delete ort.env.wasm.wasmBinary;
    const run = async x => {
        const output = await session.run({images:x});
        const tensor = output.predictions;
        try {
            if (tensor?.dims.join(",")!=="1,10,8400") throw Error("Sai kích thước đầu ra.");
            return new Float32Array(tensor.data);
        } finally { tensor?.dispose(); }
    };
    return {
        get device() { return device; },
        async predict(rgba, width, height) {
            const start = performance.now();
            const shape = letterbox(rgba,width,height);
            const x = new ort.Tensor("float32",shape.data,[1,3,640,640]);
            try {
                let result;
                try {
                    result=decide(await run(x),shape,config);
                } catch (error) {
                    if (device!=="webgpu") throw error;
                    console.warn("WebGPU",error);
                    await session.release().catch(()=>{});
                    await load("wasm");
                    result=decide(await run(x),shape,config);
                }
                return {...result,device,elapsed_ms:performance.now()-start};
            } finally { x.dispose(); }
        },
        release:()=>session.release()
    };
}
