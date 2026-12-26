import {compare, summary} from "./compare.mjs";

const $ = id=>document.getElementById(id);
const wasm = new URLSearchParams(location.search).get("device")==="wasm";
$("state").textContent = wasm ? "Chế độ WASM" : "Ưu tiên WebGPU, tự chuyển sang WASM khi cần.";
let cancelled = false;
$("cancel").onclick=()=>{ cancelled=true; $("state").textContent="Đang hoàn thành mẫu hiện tại…"; };
$("run").onclick=()=>check(false);
$("quick").onclick=()=>check(true);

async function check(quick) {
    cancelled=false;
    $("run").disabled=$("quick").disabled=true;
    $("cancel").disabled=false;
    $("save").hidden=true;
    $("details").textContent="";
    $("progress").value=0;
    const report={mode:quick?"quick":"validation", preference:wasm?"wasm":"auto",
        decode:window.browserAI.decodeOptions, rows:[]};
    try {
        const config = await fetch("/config.json").then(r=>r.json());
        report.model_sha256=config.sha256;
        const {rows,limits}=await fetch("/expected.json").then(r=>r.json());
        const probes=["WEB08127.jpg","WEB00139.jpg","WEB04973.jpg","WEB06028.jpg"];
        const selected=quick ? rows.filter(r=>r.reason==="demo" || probes.includes(r.image)) : rows;
        if (selected.length!==(quick?8:128)) throw Error("Thiếu dữ liệu E11c.");
        $("progress").max=selected.length;
        for (const {image,pt} of selected) {
            if (cancelled) break;
            $("state").textContent="Đang kiểm tra "+image;
            const start=performance.now();
            const response=await fetch("/samples/"+encodeURIComponent(image));
            if (!response.ok) throw Error("Thiếu ảnh "+image);
            const bitmap=await window.browserAI.decodeImage(await response.blob());
            let actual;
            try { actual=await window.browserAI.predict(bitmap); }
            finally { bitmap.close(); }
            report.rows.push({image,actual,total_ms:performance.now()-start,...compare(pt,actual,limits)});
            $("progress").value=report.rows.length;
            const stats=summary(report.rows);
            $("details").textContent=[
                "Đã xử lý "+stats.images+" / "+selected.length+" ảnh",
                "Khớp quyết định E8 trên "+stats.decisions_matched+" ảnh",
                "Đạt mọi tiêu chí sau xử lý trên "+stats.passed+" ảnh",
                "Thời gian xử lý trung vị "+Math.round(stats.median_ms)+" ms/ảnh"
            ].join("\n");
        }
        report.complete=report.rows.length===selected.length;
        $("state").textContent=report.complete?"Hoàn tất. Tải tệp kết quả bên dưới.":"Đã dừng. Kết quả chưa đủ mẫu.";
    } catch (error) {
        report.complete=false;
        report.error=error.message;
        $("state").textContent=error.message;
    } finally {
        report.summary=summary(report.rows);
        const link=$("save");
        if (link.href) URL.revokeObjectURL(link.href);
        link.download="E11d_results_"+report.preference+"_rgb"+(quick?"_quick":"")+(report.complete?"":"_partial")+".json";
        link.textContent="Tải "+link.download;
        link.href=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:"application/json"}));
        link.hidden=false;
        $("cancel").disabled=true;
        $("run").disabled=$("quick").disabled=false;
    }
}
