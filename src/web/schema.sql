CREATE TABLE IF NOT EXISTS alert_attempts (
    event_id TEXT PRIMARY KEY,
    attempted_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS attempts_by_time ON alert_attempts(attempted_at);
