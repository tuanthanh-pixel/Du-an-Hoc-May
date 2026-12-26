// E1 FP32 [1, 10, 8400]. E8 uses all rows after NMS, E7b uses candidates >= 1%.
const N = 8400, SIDE = 640, AREA = SIDE * SIDE;
const clip = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const f32 = Math.fround;
const even = x => x % 1 === .5 ? 2 * Math.round((x - .5) / 2) : Math.round(x);

function axis(input, output, horizontal) {
    const table = [];
    for (let i = 0; i < output; i++) {
        const pos = f32((i + .5) * (input / output) - .5);
        const base = Math.floor(pos);
        const fraction = horizontal && (base < 0 || base >= input - 1) ? 0 : pos - base;
        table.push([clip(base, 0, input - 1), clip(base + 1, 0, input - 1),
                    even(f32(1 - fraction) * 2048), even(fraction * 2048)]);
    }
    return table;
}

export function letterbox(rgba, width, height) {
    if (width < 1 || height < 1 || width * height > 4096 ** 2 || rgba.length !== width * height * 4) {
        throw Error("Ảnh không hợp lệ hoặc vượt quá 16 megapixel.");
    }
    const scale = SIDE / Math.max(width, height);
    const w = Math.max(1, even(width * scale)), h = Math.max(1, even(height * scale));
    const left = Math.floor((SIDE - w) / 2), top = Math.floor((SIDE - h) / 2);
    const xs = axis(width, w, true), ys = axis(height, h, false);
    const data = new Float32Array(3 * AREA).fill(114 / 255);
    // Match OpenCV's 8-bit INTER_LINEAR rounding before scaling to [0, 1].
    for (let y = 0; y < h; y++) {
        const [y0, y1, s, t] = ys[y];
        for (let x = 0; x < w; x++) {
            const [x0, x1, a, b] = xs[x];
            const dest = (y + top) * SIDE + x + left;
            for (let c = 0; c < 3; c++) {
                const i = y0 * width * 4 + c, j = y1 * width * 4 + c;
                const p = (rgba[i + 4*x0]*a + rgba[i + 4*x1]*b) >> 4;
                const q = (rgba[j + 4*x0]*a + rgba[j + 4*x1]*b) >> 4;
                data[c * AREA + dest] = (((p*s >> 16) + (q*t >> 16) + 2) >> 2) / 255;
            }
        }
    }
    return {data, scale, left, top, width, height};
}

function corners(data, i) {
    const x = data[i], y = data[N+i], w = data[2*N+i]/2, h = data[3*N+i]/2;
    return [f32(x-w), f32(y-h), f32(x+w), f32(y+h)];
}

function area(box) {
    return (box[2]-box[0]) * (box[3]-box[1]);
}

function overlap(a, b) {
    return Math.max(0, Math.min(a[2],b[2])-Math.max(a[0],b[0])) *
           Math.max(0, Math.min(a[3],b[3])-Math.max(a[1],b[1]));
}

function iou(a, b) {
    const inter = overlap(a,b);
    return inter / (area(a) + area(b) - inter + 1e-9);
}

export function nms(data) {
    if (!(data instanceof Float32Array) || data.length !== 10*N || !data.every(Number.isFinite)) {
        throw Error("Đầu ra ONNX không đúng định dạng Beta EDL.");
    }
    const candidates = [];
    for (let i = 0; i < N; i++) {
        const cls = Number(data[5*N+i] > data[4*N+i]);
        const conf = data[(4+cls)*N+i];
        if (conf <= f32(.001)) continue;
        const u = data[(6+cls)*N+i];
        if (u <= 0 || u > 1 || conf > 1) throw Error("Giá trị Beta EDL ngoài miền hợp lệ.");
        candidates.push({cls, conf, u, box:corners(data,i)});
    }
    const kept = [];
    for (const row of candidates.sort((a,b)=>b.conf-a.conf)) {
        if (kept.some(k=>k.cls===row.cls && iou(row.box,k.box)>.7)) continue;
        kept.push(row);
        if (kept.length === 300) break;
    }
    return kept;
}

function probability(model, values) {
    if (model.coef.length !== values.length) throw Error("Sai cấu hình mô hình rủi ro.");
    const z = values.reduce((sum, v, i)=>sum+v*model.coef[i], model.intercept);
    if (!Number.isFinite(z)) throw Error("Không tính được rủi ro.");
    return 1 / (1 + Math.exp(-z));
}

function base({conf, cls}) {
    const p = clip(conf, 1e-8, 1-1e-8);
    const z = Math.log(p/(1-p));
    return [z, cls, z*cls];
}

const strength = x => Math.log1p(100*x);

function imageFeatures(rows) {
    const top = rows[0];
    let same=0, other=0, count=0;
    for (const row of rows) {
        if (row.conf >= f32(.01)) count++;
        if (row === top) continue;
        if (row.cls===top.cls) same=Math.max(same,row.conf);
        else other=Math.max(other,row.conf);
    }
    return [...base(top), strength(same), strength(other), Math.log1p(count), Math.log(top.u)];
}

function geometry(row, data, {left,top,width,height,scale}) {
    const [x,y,r,b] = row.box;
    let count=0, mass=0;
    // Support includes pre-NMS anchors even if a stronger neighbor suppressed them.
    for (let i=0; i<N; i++) {
        if (iou(row.box,corners(data,i)) < .5) continue;
        const conf = data[(4+row.cls)*N+i];
        mass += conf;
        if (conf >= f32(.01)) count++;
    }
    return [((x+r)/2-left)/(width*scale), ((y+b)/2-top)/(height*scale),
            Math.log(Math.max(.01,r-x)/(width*scale)), Math.log(Math.max(.01,b-y)/(height*scale)),
            Math.log1p(count), Math.log1p(mass)];
}

function spatial(row, candidates) {
    let same=0, other=0, higher=0, rivals=0, far=0, samePeak=0, otherPeak=0;
    let bestIoU=0, covered=0, rivalPeak=0, otherOverlap=0, weakerPeak=0;
    for (const b of candidates) {
        if (b === row) continue;
        const ratio = iou(row.box,b.box);
        const cover = overlap(row.box,b.box)/Math.max(1e-12,area(row.box));
        if (row.cls !== b.cls) {
            other++;
            otherPeak=Math.max(otherPeak,b.conf);
            otherOverlap=Math.max(otherOverlap,cover*b.conf);
            continue;
        }
        same++;
        samePeak=Math.max(samePeak,b.conf);
        if (ratio < .1) far++;
        if (b.conf > row.conf) {
            higher++;
            if (ratio >= .3) rivals++;
            bestIoU=Math.max(bestIoU,ratio);
            covered=Math.max(covered,cover);
            rivalPeak=Math.max(rivalPeak,ratio*b.conf);
        } else weakerPeak=Math.max(weakerPeak,ratio*b.conf);
    }
    return [strength(samePeak),strength(otherPeak),Math.log1p(same),Math.log1p(other),
            Math.log1p(higher),bestIoU,covered,strength(rivalPeak),strength(otherOverlap),
            strength(weakerPeak),Math.log1p(rivals),Math.log1p(far)];
}

export function decide(data, shape, {e8,e7b}) {
    const rows = nms(data);
    const candidates = rows.filter(r=>r.conf>=f32(.01));
    const threshold = e8.thresholds["0.9"];
    const {width,height,scale,left,top} = shape;
    const result = {width,height,detector:"YOLO11n Beta EDL",policy:e8.policy,target_recall:.9,
        alert_score_threshold:threshold,decision:"no_candidate",background_risk:null,
        boxes:[],alert_without_visible_box:false};
    if (!candidates.length) return result;
    const score = probability(e8,imageFeatures(rows));
    result.background_risk=1-score;
    result.decision=score>=threshold ? "alert" : "review";
    const imageProb = probability(e7b.image,imageFeatures(candidates));
    for (const r of candidates) {
        if (r.conf < e8.display) continue;
        const features = [...base(r), ...geometry(r,data,shape), ...spatial(r,candidates), Math.log(r.u)];
        const xyxy = r.box.map((v,i)=>clip((v-(i%2?top:left))/scale,0,i%2?height:width));
        result.boxes.push({class:r.cls?"fire":"smoke",confidence:r.conf,beta_u:r.u,
            fp_risk:1-imageProb*probability(e7b,features),xyxy});
    }
    result.alert_without_visible_box = result.decision==="alert" && !result.boxes.length;
    return result;
}
