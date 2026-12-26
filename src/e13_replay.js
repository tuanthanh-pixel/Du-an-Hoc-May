"use strict";

// Use the same temporal state machines as the viewer. Never contact the bot.
const AlertWindow=require("./e9/temporal.js");
const {AlertEpisodes}=require("./e9/events.js");

function replay(clips,shared) {
    const episodes=new AlertEpisodes();
    let offset=0;
    return clips.map(({clip,kind,duration_s,frames})=>{
        const votes=new AlertWindow();
        const tracker=shared?episodes:new AlertEpisodes();
        tracker.reset();
        const row={clip,kind,samples:frames.length,alerts:0,events:0,repeated:0,notices:0,
            first_alert_s:null,first_notice_s:null,wait_s:null,notice_times_s:[],blocked_s:[]};
        for (const {decision,time_s:t} of frames) {
            const state=votes.observe(decision,t);
            const action=tracker.observe({decision,...state},1000*(offset+t));
            if (decision==="alert") {
                row.alerts++;
                row.first_alert_s??=t;
            }
            if (!action) continue;
            if (action.fresh) row.events++;
            if (action.level!=="repeated") continue;
            row.repeated++;
            if (action.notify) {
                row.notices++;
                row.notice_times_s.push(t);
                row.first_notice_s??=t;
                row.wait_s=row.first_notice_s-row.first_alert_s;
            } else row.blocked_s.push(t);
        }
        if (shared) offset+=duration_s;
        return row;
    });
}

if (require.main===module) {
    const inputs=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
    const rows={};
    for (const [policy,clips] of Object.entries(inputs)) rows[policy]=replay(clips,false);
    rows.continuous=replay(inputs.e8,true);
    process.stdout.write(JSON.stringify(rows));
}
module.exports={replay};
