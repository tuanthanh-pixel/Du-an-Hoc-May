"use strict";

// Use source time so slow processing does not break a sequential OpenCV replay.
class AlertWindow {
    constructor() { this.reset(); }

    reset() {
        this.samples = [];
        this.previous = null;
    }

    observe(decision, seconds) {
        if (this.previous !== null && (seconds <= this.previous || seconds - this.previous > 2)) {
            this.reset();
        }
        this.previous = seconds;
        this.samples = [...this.samples.slice(-2), decision];
        const count = this.samples.filter(state => state === "alert").length;
        // E11a can carry a positive vote into a review. Only upgrade an actual E8 alert.
        const vote = decision !== "no_candidate" && count >= 2;
        return {
            sample_s: seconds,
            recent: this.samples.slice(),
            alert_count: count,
            vote_2of3: vote,
            alert_level: decision === "alert" ? (vote ? "repeated" : "initial") : decision
        };
    }
}

if (typeof module !== "undefined") module.exports = AlertWindow;
