export function compare(pt, actual, limits) {
    const errors = {}, issues = [];
    for (const field of ["decision","alert_without_visible_box","alert_score_threshold"]) {
        if (pt[field] !== actual[field]) issues.push(field);
    }
    function diff(key,a,b) {
        if (!Number.isFinite(a) || !Number.isFinite(b)) throw Error("Giá trị không hợp lệ "+key);
        errors[key]=Math.max(errors[key] ?? 0,Math.abs(a-b));
    }
    if ((pt.background_risk===null)!==(actual.background_risk===null)) issues.push("candidate");
    else if (pt.background_risk!==null) diff("background_risk",pt.background_risk,actual.background_risk);
    if (pt.boxes.length!==actual.boxes.length) issues.push("box_count");
    else if (pt.boxes.some((b,i)=>b.class!==actual.boxes[i].class)) issues.push("classes");
    else pt.boxes.forEach((box,i)=>{
        const other=actual.boxes[i];
        for (const key of ["confidence","beta_u","fp_risk"]) diff(key,box[key],other[key]);
        box.xyxy.forEach((value,j)=>diff("xyxy",value,other.xyxy[j]));
    });
    for (const [key,value] of Object.entries(errors)) if (value>limits[key]) issues.push(key);
    return {errors,issues};
}

export function summary(rows) {
    const times = rows.map(r=>r.actual.elapsed_ms).sort((a,b)=>a-b);
    const counts = {};
    for (const row of rows) {
        const device=row.actual.device;
        counts[device]=(counts[device] || 0)+1;
    }
    const mid=Math.floor(times.length/2);
    return {images:rows.length, devices:counts, passed:rows.filter(r=>!r.issues.length).length,
        decisions_matched:rows.filter(r=>!r.issues.includes("decision")).length,
        median_ms:times.length ? (times[mid]+times[Math.floor((times.length-1)/2)])/2 : null};
}
