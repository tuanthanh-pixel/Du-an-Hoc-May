// Pages production only. The browser never chooses a recipient or supplies free text.
const SITE = "https://canh-rung.pages.dev";
const probability = x => Number.isFinite(x) && x >= 0 && x <= 1;
const percent = x => (100*x).toFixed(1).replace(".", ",")+"%";
const reply = (status, code, extra={}) => Response.json({code, ...extra}, {
    status, headers: {"Cache-Control":"no-store", "X-Content-Type-Options":"nosniff"}
});

function caption(event) {
    if (event.kind === "test") return "Canh Rừng · Thử kết nối Telegram\nĐây là tin thử, không có cảnh báo cháy.";
    if (event.kind !== "alert" || !["Video","Webcam"].includes(event.origin) ||
        !probability(event.score) || !Array.isArray(event.boxes) || event.boxes.length > 4) return null;
    const time = new Date().toLocaleString("vi-VN", {timeZone:"Asia/Ho_Chi_Minh"});
    const lines = ["Canh Rừng · Cảnh báo lặp lại, cần xác minh", event.origin+" · "+time+" (GMT+7)",
        "Điểm cảnh báo "+percent(event.score)];
    if (event.deferred === true) lines.push("Tin đã chờ giới hạn gửi. Mốc trên là giờ gửi.");
    if (!event.boxes.length) lines.push("Không có hộp đạt ngưỡng hiển thị 25%.");
    for (const box of event.boxes) {
        if (!["smoke","fire"].includes(box?.class) ||
            ![box.confidence, box.beta_u, box.fp_risk].every(probability)) return null;
        lines.push([box.class === "fire" ? "Lửa" : "Khói", "tin cậy "+percent(box.confidence),
            "bất định "+percent(box.beta_u), "rủi ro sai "+percent(box.fp_risk)].join(" · "));
    }
    return lines.join("\n");
}

// Reserve before contacting Telegram. A timeout may mean the message already arrived.
async function reserve(db, id) {
    const result = await db.prepare(`
        INSERT OR IGNORE INTO alert_attempts (event_id, attempted_at)
        SELECT ?, unixepoch()
        WHERE NOT EXISTS (SELECT 1 FROM alert_attempts WHERE attempted_at > unixepoch()-30)
    `).bind(id).run();
    if (result.meta.changes !== 1) {
        // A duplicate ID has already been reserved, possibly with an unknown outcome.
        const row = await db.prepare(`
            SELECT max(1, attempted_at + 30 - unixepoch()) AS seconds
            FROM alert_attempts
            WHERE NOT EXISTS (SELECT 1 FROM alert_attempts WHERE event_id = ?)
            ORDER BY attempted_at DESC LIMIT 1
        `).bind(id).first();
        return row ? Math.min(30,row.seconds) : null;
    }
    await db.prepare("DELETE FROM alert_attempts WHERE attempted_at < unixepoch()-86400").run();
    return 0;
}

export async function onRequest({request, env}) {
    if (request.method !== "POST") return reply(405,"method");
    if (new URL(request.url).origin !== SITE || request.headers.get("Origin") !== SITE)
        return reply(403,"origin");
    if (!env.ALERTS) return reply(503,"storage");
    if (!env.TELEGRAM_BOT_TOKEN || !/^-?[1-9]\d{0,17}$/.test(env.TELEGRAM_CHAT_ID) ||
        !/^cr_[\w-]{43}$/.test(env.OPERATOR_KEY || "")) return reply(503,"unconfigured");
    const bearer = request.headers.get("Authorization");
    if (!bearer || bearer !== "Bearer "+env.OPERATOR_KEY) return reply(401,"unauthorized");
    const size = Number(request.headers.get("Content-Length"));
    if (!size || size > 2*1024*1024) return reply(413,"size");
    let event, photo, text;
    try {
        const data = await request.formData();
        event = JSON.parse(data.get("event"));
        photo = data.get("photo");
        if (event.kind === "verify") return reply(200,"ready",{recipient:env.TELEGRAM_LABEL || "Nơi nhận đã cấu hình"});
        text = caption(event);
        if (!text || !/^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/.test(event.id))
            return reply(400,"event");
        if (photo !== null) {
            if (event.kind !== "alert" || event.sharePhoto !== true || photo.type !== "image/jpeg" ||
                new DataView(await photo.slice(0,2).arrayBuffer()).getUint16(0) !== 0xffd8)
                return reply(400,"photo");
        }
    } catch { return reply(400,"invalid"); }
    try {
        const wait=await reserve(env.ALERTS,event.id);
        if (wait!==0) return reply(429,"limited",wait ? {retryAfter:wait} : {});
    } catch { return reply(503,"storage"); }
    try {
        const body = new FormData();
        body.set("chat_id",env.TELEGRAM_CHAT_ID);
        body.set(photo ? "caption" : "text",text);
        if (photo) body.set("photo",photo,"canh-rung.jpg");
        const method = photo ? "sendPhoto" : "sendMessage";
        const response = await fetch("https://api.telegram.org/bot"+env.TELEGRAM_BOT_TOKEN+"/"+method,
            {method:"POST",body,redirect:"error",signal:AbortSignal.timeout(10000)});
        if (!response.ok || (await response.json()).ok !== true) return reply(502,"rejected");
        return reply(200,photo ? "sent_photo" : "sent");
    } catch { return reply(504,"unknown"); }
}
