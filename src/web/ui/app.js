"use strict";

const $ = id => document.getElementById(id);
const browserAI = window.browserAI;
if (document.body?.dataset?.device==="browser" && !browserAI) {
    $("error").hidden = false;
    $("error").textContent = "Không tải được bộ xử lý trên thiết bị. Hãy tải lại trang.";
    throw Error("Browser runtime unavailable");
}
const sampleURL = name => (browserAI ? "/samples/" : "/api/sample/")+encodeURIComponent(name);
const labels = {image:"Chọn ảnh", video:"Chọn video", webcam:"Bật webcam", rtsp:"Kết nối RTSP"};
const instructions = {
    image:"Chọn ảnh JPEG, PNG hoặc WebP để phân tích.",
    video:"Chọn tệp MP4 hoặc WebM để phát liên tục hoặc phân tích từng giây.",
    webcam:"Bật webcam và cho phép trình duyệt sử dụng camera.",
    rtsp:"Kết nối camera đã cấu hình trên máy này."
};
const decisions = {alert:"Cảnh báo", initial:"Cảnh báo ban đầu", repeated:"Cảnh báo lặp lại", review:"Cần kiểm tra", no_candidate:"Không có ứng viên"};
const sampleNames = {"AoF04430.jpg":"Sườn núi", "AoF05949.jpg":"Khói xa", "AoF04442.jpg":"Đám cháy", "AoF02878.jpg":"Ảnh nền"};
const pct = v => (100*v).toFixed(1).replace(".", ",") + "%";
const elapsed = t => new Date(t*1000).toISOString().slice(11,19);
const sleep = ms => new Promise(resolve => setTimeout(resolve,ms));
const scene = $("scene");
const alerts = new AlertWindow();
const player = $("player");
let closePlayer, revision = 0;
const video = document.createElement("video");
video.muted = true;
video.playsInline = true;
let mode = "image", config, generation = 0, current, image, socket, stream, videoUrl;
let historyRows = [], chain = Promise.resolve();

function element(tag, text, cls="") {
    const node = document.createElement(tag);
    node.className = cls;
    node.textContent = text;
    return node;
}

function draw(target=scene, evidence=false) {
    if (!image) return;
    const longest = Math.max(image.width,image.height);
    const scale = evidence ? Math.min(1,1024/longest) : Math.max(1,760/longest);
    target.width = Math.max(1,Math.round(image.width*scale));
    target.height = Math.max(1,Math.round(image.height*scale));
    const ctx = target.getContext("2d");
    if (target!==scene || player.hidden) {
        ctx.drawImage(image,0,0,target.width,target.height);
    } else if (!current || player.currentTime-current.sample_s>1.25) {
        target.hidden = true;
        return;
    }
    if ((!evidence && !$("overlay").checked) || !current) return;
    const unit = target.width/760;
    ctx.scale(unit,unit);
    ctx.font = "600 14px Segoe UI, sans-serif";
    ctx.lineWidth = 2.5;
    const taken = [];
    for (const [index,box] of current.boxes.entries()) {
        const [x,y,right,bottom] = box.xyxy.map(v => v*760/image.width);
        const fire = box.class === "fire";
        const text = (fire ? "Lửa" : "Khói") + " " + (index+1) + "  ·  " + pct(box.confidence);
        const w = Math.ceil(ctx.measureText(text).width) + 18;
        const left = Math.max(0,Math.min(x-1,760-w));
        let top = y>29 ? y-26 : y;
        for (const rect of taken) {
            if (left<rect.right && left+w>rect.x && Math.abs(top-rect.y)<27) top=rect.y+27;
        }
        top = Math.max(0,Math.min(top, target.height/unit-27));
        taken.push({x:left,y:top,right:left+w});
        ctx.strokeStyle = ctx.fillStyle = fire ? "#ff6a30" : "#53ddf7";
        ctx.strokeRect(x,y,right-x,bottom-y);
        ctx.fillRect(left,top,w,26);
        ctx.fillStyle = "#0a211f";
        ctx.fillText(text,left+9,top+18);
    }
}

function render(result, waiting="Chờ dữ liệu") {
    current = result;
    const state = result?.alert_level || result?.decision;
    $("recent").hidden = !result?.recent;
    $("sampleBadge").hidden = !result?.recent;
    if (result?.recent) {
        $("voteCount").textContent = result.alert_count+" / "+result.recent.length+" mẫu báo";
        $("sampleTime").textContent = "Mẫu "+result.time.split(" / ")[0];
        $("sampleBadge").className = state;
        $("sampleBadge").textContent = decisions[state]+" · "+$("sampleTime").textContent;
        const names = {alert:"Báo",review:"Kiểm tra",no_candidate:"Trống"};
        $("votes").replaceChildren(...[null,null,null,...result.recent].slice(-3)
            .map(value=>element("span",names[value] || "—",value || "")));
    }
    $("status").textContent = state ? decisions[state] : waiting;
    $("verdict").className = state || "";
    $("verdict").querySelector("use").setAttribute("href",result?.decision==="alert"?"#warn":"#target");
    $("explain").textContent = !state ? "" : result.alert_without_visible_box ?
        "Vượt ngưỡng dù không có hộp đạt 25%." : {
            alert:"Điểm toàn ảnh đạt ngưỡng cảnh báo.",
            review:"Có dấu hiệu dưới ngưỡng cảnh báo.",
            no_candidate:"Không có hộp nào đạt độ tin cậy 1%."
        }[result.decision];
    $("latency").textContent = result ? Math.round(result.elapsed_ms)+" ms" : "";
    $("scores").hidden = !state || result.background_risk===null;
    if (!$("scores").hidden) {
        const score = 1-result.background_risk;
        $("score").textContent = pct(score);
        $("level").style.width = score*100+"%";
        $("threshold").style.left = result.alert_score_threshold*100+"%";
        $("cut").textContent = "Ngưỡng "+pct(result.alert_score_threshold);
        $("risk").textContent = "Rủi ro nền "+pct(result.background_risk);
    }
    $("objects").replaceChildren();
    $("count").textContent = result?.boxes.length ?? 0;
    if (!result?.boxes.length) {
        $("objects").append(element("div",state ? "Chưa có hộp đạt ngưỡng hiển thị 25%." :
            "Độ tin cậy, bất định và rủi ro sai sẽ hiện ở đây sau khi phân tích.", "empty"));
    }
    result?.boxes.forEach((box,index) => {
        const item = element("div","","object "+box.class);
        const name = element("strong",(box.class==="fire"?"Lửa ":"Khói ")+(index+1));
        name.prepend(element("span","","dot"));
        const details = element("div","","details");
        for (const [key,value] of [["Độ tin cậy",box.confidence],["Bất định",box.beta_u],["Rủi ro sai",box.fp_risk]]) {
            const cell=element("div",pct(value));
            cell.prepend(element("small",key));
            details.append(cell);
        }
        item.append(name,details);
        $("objects").append(item);
    });
    $("json").disabled = $("save").disabled = !state;
    draw();
}

function stop() {
    generation++;
    window.e13?.segment();
    alerts.reset();
    window.alertCenter?.reset();
    closePlayer?.();
    closePlayer = null;
    $("sampleOnly").disabled = false;
    if (image && current) {
        scene.hidden = false;
        draw();
    }
    stream?.getTracks().forEach(track => track.stop());
    stream = null;
    socket?.close();
    socket = null;
    video.pause();
    video.srcObject = null;
    video.removeAttribute("src");
    video.load();
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    videoUrl = null;
    $("stop").hidden = true;
    $("choose").disabled = mode==="rtsp" && !config?.rtsp;
    if (!current) {
        $("placeholder").hidden = false;
        $("placeholder").disabled = $("choose").disabled;
        scene.hidden = $("full").hidden = true;
        $("placeholder").textContent = instructions[mode];
        render(null);
    }
}

function reset(name) {
    stop();
    image?.close();
    image = null;
    historyRows = [];
    $("filename").textContent = name;
    $("size").textContent = "";
    $("error").hidden = $("history").hidden = $("scene").hidden = $("full").hidden = true;
    $("entries").replaceChildren();
    $("videoProgress").hidden = true;
    $("placeholder").hidden = false;
    $("placeholder").disabled = false;
    $("placeholder").textContent = instructions[mode];
    $("hint").textContent = mode==="image"?"Hoặc kéo thả ảnh vào đây":"Lấy mẫu 1 khung/giây";
    for (const btn of $("samples").children) btn.setAttribute("aria-pressed",String(btn.title===name));
    render(null);
    return generation;
}

function failure(id,error) {
    if (id!==generation) return;
    stop();
    $("videoProgress").hidden=true;
    $("error").hidden = false;
    $("error").textContent = error.name==="NotAllowedError" ? "Chưa có quyền mở webcam." :
        error.message || "Không đọc được nguồn dữ liệu.";
}

function log(result) {
    historyRows.push(result);
    if (historyRows.length>1800) historyRows.shift();
    $("history").hidden = false;
    $("summary").textContent = historyRows.length+" khung gần nhất · "+
        historyRows.filter(x=>x.alert_level==="initial").length+" báo ban đầu · "+
        historyRows.filter(x=>x.alert_level==="repeated").length+" báo lặp lại · "+
        historyRows.filter(x=>x.decision==="review").length+" cần kiểm tra";
    $("entries").prepend(element("div",result.time+"   ·   "+decisions[result.alert_level]+"   ·   "+result.boxes.length+" hộp"));
    if ($("entries").children.length>5) $("entries").lastChild.remove();
}

// Serialize requests even when the user changes sources during the first model load.
function submit(id, blob, time="", seconds=performance.now()/1000, version=revision) {
    const started=blob?.captureStart ?? performance.now();
    const valid = ()=>id===generation && version===revision;
    const run = async () => {
        if (!valid()) { blob?.bitmap?.close(); return; }
        if (!blob || blob.size>16*1024*1024) throw Error("Chọn ảnh nhỏ hơn 16 MB.");
        let result, next;
        if (browserAI) {
            next = blob.bitmap || await browserAI.decodeImage(blob);
            if (!valid()) { next.close(); return; }
            try { result = await browserAI.predict(next); }
            catch (error) { next.close(); throw error; }
        } else {
            const response = await fetch("/api/predict",{method:"POST",body:blob});
            if (!valid()) return;
            if (!response.ok) {
                const data = await response.json().catch(()=>({}));
                throw Error(data.detail || "Phân tích thất bại. Kiểm tra cửa sổ chạy E9.");
            }
            result = await response.json();
            next = await createImageBitmap(blob);
        }
        if (!valid()) { next.close(); return; }
        image?.close();
        image = next;
        $("scene").hidden = $("full").hidden = false;
        $("placeholder").hidden = true;
        $("size").textContent = time || result.width+" × "+result.height;
        result.source = $("filename").textContent;
        result.time = time;
        if (mode!=="image") Object.assign(result, alerts.observe(result.decision,seconds));
        render(result);
        if (mode!=="image") log(result);
        const measurement=window.e13?.sample(result,mode,started);
        window.alertCenter?.observe(result,mode,canvas=>draw(canvas,true),measurement);
    };
    chain = chain.then(run).catch(e=>{ if (valid()) failure(id,e); });
    return chain;
}

async function openImage(name,file) {
    const id = reset(name);
    $("placeholder").disabled=true;
    render(null,"Đang phân tích…");
    $("placeholder").textContent = "Đang xử lý ảnh trên máy…";
    try {
        const blob = file || await fetch(sampleURL(name)).then(r=>r.blob());
        if (id!==generation) return;
        if (!file) {
            const preview = browserAI ? await browserAI.decodeImage(blob) : await createImageBitmap(blob);
            if (id!==generation) { preview.close(); return; }
            image=preview;
            $("scene").hidden=false;
            $("placeholder").hidden=true;
            draw();
        }
        await submit(id,blob);
    } catch (e) { failure(id,e); }
}

function sampler(source) {
    const buf = document.createElement("canvas");
    const ratio = Math.min(1,1280/Math.max(source.videoWidth,source.videoHeight));
    buf.width = Math.max(1,Math.round(source.videoWidth*ratio));
    buf.height = Math.max(1,Math.round(source.videoHeight*ratio));
    const ctx = buf.getContext("2d");
    return ()=>{
        const captureStart=performance.now();
        ctx.drawImage(source,0,0,buf.width,buf.height);
        if (browserAI) return createImageBitmap(buf).then(bitmap=>({bitmap,captureStart}));
        return new Promise(resolve=>buf.toBlob(resolve,"image/png"));
    };
}

function sampledClip(id,file,project,automatic=false) {
    if (file && file.size>config.video_limit) {
        return failure(id,Error("OpenCV nhận tệp tối đa 256 MiB. Đặt video ở thư mục gốc dự án rồi tải lại trang và chọn tên video."));
    }
    $("hint").textContent = automatic ? "Đã chuyển sang OpenCV" : "OpenCV · từng giây";
    $("sampleOnly").disabled = true;
    openClip(id,file,project);
}

// Playback has its own clock. Only capture when the previous request has finished.
function playClip(id,file,project) {
    const seek = $("seek");
    let capture, timer, busy=false, last=-Infinity, dragging=false;
    const timeout = setTimeout(fallback,15000);
    closePlayer = ()=>{
        $("firstFrame").hidden=true;
        clearTimeout(timeout);
        clearInterval(timer);
        player.onloadeddata = player.onerror = player.onseeking = player.onseeked = null;
        player.onplay = player.onpause = player.onended = null;
        $("play").onclick = seek.oninput = seek.onchange = null;
        player.hidden = $("transport").hidden = true;
        player.pause();
        player.removeAttribute("src");
        player.load();
    };
    function fallback() {
        if (id!==generation) return;
        if (browserAI) return failure(id,Error("Trình duyệt không đọc được video. Hãy thử MP4 H.264, WebM hoặc bản local có OpenCV."));
        const next = reset(project || file.name);
        $("stop").hidden = false;
        $("choose").disabled = true;
        $("placeholder").textContent = "Không phát được trực tiếp. Đang mở bằng OpenCV từ đầu…";
        sampledClip(next,file,project,true);
    }
    function clearSample() {
        revision++;
        window.e13?.segment();
        window.alertCenter?.reset();
        last = -Infinity;
        alerts.reset();
        image?.close();
        image = null;
        scene.hidden = true;
        $("size").textContent = "";
        render(null,"Đang tìm khung hình…");
    }
    async function tick() {
        if (id!==generation || player.seeking || !capture) return;
        const t = player.currentTime;
        if (!dragging) seek.value = t;
        $("clock").textContent = elapsed(dragging ? Number(seek.value) : t)+" / "+elapsed(player.duration);
        if (current && t-current.sample_s>1.25) {
            scene.hidden = $("sampleBadge").hidden = true;
        }
        if (busy || dragging || player.readyState<2 || t-last<1 || t>=player.duration) return;
        busy = true;
        last = t;
        const version = revision;
        try {
            const blob = await capture();
            if (id===generation && version===revision) {
                const stamp = elapsed(t)+","+Math.floor((t%1)*10);
                await submit(id,blob,stamp,t,version);
            } else blob?.bitmap?.close();
        } catch (error) {
            if (version===revision) failure(id,error);
        } finally { busy = false; }
    }
    function resume() {
        player.play().catch(error=>{
            if (id!==generation || error.name==="AbortError") return;
            if (error.name==="NotAllowedError") $("play").textContent = "Phát";
            else fallback();
        });
    }
    player.onerror = fallback;
    player.onloadeddata = ()=>{
        if (id!==generation || capture) return;
        clearTimeout(timeout);
        if (!Number.isFinite(player.duration) || !player.videoWidth) return fallback();
        capture = sampler(player);
        player.hidden = $("transport").hidden = $("full").hidden = false;
        $("placeholder").hidden = true;
        $("hint").textContent = "Đang chờ mẫu đầu";
        $("firstFrame").hidden=false;
        $("play").disabled=seek.disabled=true;
        render(null,"Đang phân tích mẫu đầu…");
        seek.max = player.duration;
        seek.oninput = ()=>{ dragging = true; };
        seek.onchange = ()=>{
            dragging = false;
            player.currentTime = Number(seek.value);
        };
        player.onseeking = clearSample;
        player.onseeked = tick;
        player.onplay = ()=>{ $("play").textContent = "Tạm dừng"; };
        player.onpause = ()=>{ $("play").textContent = "Phát"; };
        player.onended = ()=>{ $("play").textContent = "Phát lại"; };
        let autoplay = true;
        $("play").textContent = "Phát";
        $("play").onclick = ()=>{
            autoplay = false;
            if (player.paused) resume();
            else player.pause();
        };
        // On a cold CPU the first prediction can take most of a short clip.
        tick().then(()=>{
            if (id!==generation) return;
            $("firstFrame").hidden=true;
            $("play").disabled=seek.disabled=false;
            $("hint").textContent = "Khoảng 1 mẫu/giây";
            if (autoplay) resume();
        });
        timer = setInterval(tick,100);
    };
    player.src = project ? "/api/clip/"+encodeURIComponent(project) : (videoUrl=URL.createObjectURL(file));
}

function progress(value,total,message) {
    $("videoProgress").hidden = false;
    $("progress").max = total;
    $("progress").value = value;
    $("progressText").textContent = message;
}

// The server reads one frame only after the previous prediction has finished.
function openClip(id,file,project) {
    const ws = socket = new WebSocket("ws://"+location.host+"/api/video");
    let offset=0, second=0, duration=0, total=0;
    const active = ()=>id===generation && ws.readyState===WebSocket.OPEN;
    ws.onopen = ()=>{
        if (active()) ws.send(JSON.stringify(project ? {project} : {bytes:file.size}));
    };
    ws.onclose = event=>{
        if (id!==generation || (total && second===total)) return;
        failure(id,Error(event.code===1003 ? "OpenCV không đọc được video. Kiểm tra định dạng hoặc tệp bị lỗi." :
            "Kết nối đọc video bị ngắt. Hãy kiểm tra phiên khác hoặc khởi động lại E9."));
    };
    ws.onmessage = async event=>{
        if (id!==generation) return;
        try {
            if (typeof event.data==="string") {
                const msg = JSON.parse(event.data);
                if (msg.read) {
                    const part = file.slice(offset,offset+msg.read);
                    offset += part.size;
                    progress(offset,file.size,"Đang đọc tệp cục bộ · "+Math.round(offset/file.size*100)+"%");
                    if (active()) ws.send(part);
                } else {
                    duration = msg.duration;
                    total = Math.ceil(duration);
                    progress(0,total,"Đang giải mã khung đầu tiên…");
                    if (active()) ws.send("next");
                }
                return;
            }
            const tick = performance.now();
            const stamp = elapsed(second)+" / "+elapsed(duration);
            second++;
            if (second===1) {
                const preview = await createImageBitmap(event.data);
                if (id!==generation) { preview.close(); return; }
                image=preview;
                $("scene").hidden=false;
                $("placeholder").hidden=true;
                render(null,"Đang phân tích video…");
            }
            progress(second-1,total,"Đang phân tích khung "+second+"/"+total+" · "+stamp);
            await submit(id,event.data,stamp,second-1);
            if (id!==generation) return;
            if (second===total) {
                stop();
                $("hint").textContent="Đã hết video";
                progress(total,total,"Hoàn tất · "+total+" khung đã phân tích");
                return;
            }
            await sleep(Math.max(0,1000-(performance.now()-tick)));
            if (active()) ws.send("next");
        } catch (e) { failure(id,e); }
    };
}

function connectCamera(id) {
    const ws = socket = new WebSocket("ws://"+location.host+"/api/camera");
    let processing = false;
    ws.onmessage = async event => {
        if (processing || id!==generation) return;
        processing = true;
        await submit(id,event.data,new Date().toLocaleTimeString("vi-VN"));
        processing = false;
    };
    ws.onclose = ()=>failure(id,Error("Mất kết nối RTSP. Kiểm tra camera hoặc phiên đang dùng."));
}

async function start(file,project) {
    const id = reset(project || file?.name || (mode==="webcam"?"Webcam":"Camera RTSP"));
    window.alertCenter?.newSource?.();
    browserAI?.prepare?.();
    $("stop").hidden = false;
    $("choose").disabled = true;
    $("placeholder").textContent = "Đang kết nối nguồn…";
    $("placeholder").disabled=true;
    render(null,"Đang chuẩn bị…");
    try {
        if (mode==="rtsp") return connectCamera(id);
        if (mode==="video") {
            $("sampleOnly").disabled = true;
            if (!browserAI && $("sampleOnly").checked) return sampledClip(id,file,project);
            return playClip(id,file,project);
        }
        const media = await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1280}},audio:false});
        if (id!==generation) { media.getTracks().forEach(track=>track.stop()); return; }
        stream = media;
        media.getVideoTracks()[0].onended = ()=>failure(id,Error("Webcam đã ngắt kết nối."));
        video.srcObject = media;
        await video.play();
        if (id!==generation) return;
        const capture = sampler(video);
        while (id===generation) {
            const tick = performance.now();
            const stamp = new Date().toLocaleTimeString("vi-VN");
            await submit(id,await capture(),stamp,tick/1000);
            await sleep(Math.max(0,1000-(performance.now()-tick)));
        }
    } catch(e) { failure(id,e); }
}

function selectMode(next) {
    if (mode===next && current) return;
    mode = next;
    reset({image:"Nguồn ảnh",video:"Video cục bộ",webcam:"Webcam",rtsp:"Camera RTSP"}[mode]);
    for (const tab of document.querySelectorAll("nav button")) tab.setAttribute("aria-pressed",String(tab.dataset.mode===mode));
    $("choose").querySelector("span").textContent = labels[mode];
    $("picker").accept = mode==="image"?"image/jpeg,image/png,image/webp":"video/mp4,video/webm";
    $("examples").hidden = mode!=="image" || !config?.samples.length;
    $("videoMode").hidden = mode!=="video" || !!browserAI;
    $("clips").hidden = mode!=="video" || !config?.videos?.length;
    if (mode==="rtsp" && !config?.rtsp) $("placeholder").textContent="Chưa cấu hình E9_RTSP_URL. Xem docs/deployment/local.md để kết nối camera.";
}

function openFile(file) {
    if (!file) return;
    if (mode==="image") {
        if (file.size>16*1024*1024 || !["image/jpeg","image/webp","image/png"].includes(file.type)) {
            return failure(reset("Nguồn ảnh"),Error("Chọn ảnh JPEG, PNG hoặc WebP tối đa 16 MB."));
        }
        openImage(file.name,file);
    } else if (mode==="video") start(file);
}

function download(blob,name) {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = (browserAI ? "E11d-" : "E11b-")+name;
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),1000);
}

function saveData(data,name) {
    download(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}),name+".json");
}

$("json").onclick = ()=>saveData(current,"ket-qua");
$("log").onclick = ()=>saveData(historyRows,"nhat-ky");
$("save").onclick = ()=>{
    const output = document.createElement("canvas");
    draw(output);
    output.toBlob(blob=>download(blob,"khung-hinh.png"));
};
$("guide").onclick = ()=>$("manual").showModal();
$("placeholder").onclick = ()=>$("choose").click();
$("close").onclick = ()=>$("manual").close();
$("overlay").onchange = ()=>draw();
$("full").onclick = ()=>document.fullscreenElement ? document.exitFullscreen() : $("stage").requestFullscreen();
$("choose").onclick = ()=>{
    if (!["image","video"].includes(mode)) return start();
    $("picker").click();
    if (!navigator.connection?.saveData) browserAI?.prepare?.();
};
$("stop").onclick = ()=>{ stop(); $("hint").textContent="Đã dừng"; $("progressText").textContent="Đã dừng"; };
$("picker").onchange = e=>{ openFile(e.target.files[0]); e.target.value=""; };
$("drop").ondragover = e=>e.preventDefault();
$("drop").ondrop = e=>{ e.preventDefault(); openFile(e.dataTransfer.files[0]); };
for (const tab of document.querySelectorAll("nav button")) tab.onclick=()=>selectMode(tab.dataset.mode);
window.addEventListener("pagehide",stop);

async function init() {
    if (browserAI) {
        config = {samples:window.browserSamples || [],videos:[],rtsp:false};
        instructions.video="Chọn video MP4 hoặc WebM để phân tích trên thiết bị này.";
        $("local").textContent="AI trên thiết bị";
        $("engine").hidden=false;
        $("prepareAI").onclick=()=>browserAI.prepare();
    } else {
        config = await fetch("/api/info").then(r=>r.json());
        $("local").textContent = "Cục bộ · "+config.device.toUpperCase();
    }
    for (const name of config.videos || []) {
        const button = element("button","▶  "+name);
        button.onclick = ()=>start(null,name);
        $("clipList").append(button);
    }
    for (const name of config.samples) {
        const btn = element("button","");
        btn.title = name;
        const img = new Image();
        img.src = sampleURL(name);
        img.alt = "";
        btn.append(img,element("span",sampleNames[name] || name));
        btn.onclick = ()=>openImage(name);
        $("samples").append(btn);
    }
    if (!generation) {
        selectMode(location.hash==="#video" ? "video" : "image");
        if (!browserAI && mode==="image" && config.samples.length) openImage(config.samples[0]);
    }
}
init().catch(e=>failure(generation,browserAI ? e : Error("Không kết nối được máy chủ E9.")));
