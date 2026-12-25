import type { DatabaseSync } from 'node:sqlite';

// The first competition runs in period 0. Each reset starts a new period.
export function migrateCompetition(db: DatabaseSync) {
  db.exec('BEGIN IMMEDIATE');
  try {
    db.exec(`
      CREATE TABLE IF NOT EXISTS departments (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL COLLATE NOCASE UNIQUE,
        active INTEGER NOT NULL CHECK(active IN (0,1))
      );
      CREATE TABLE IF NOT EXISTS games (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL COLLATE NOCASE UNIQUE,
        active INTEGER NOT NULL CHECK(active IN (0,1)),
        key_hash TEXT NOT NULL UNIQUE,
        completed_points INTEGER NOT NULL CHECK(completed_points BETWEEN 0 AND 10000),
        won_points INTEGER NOT NULL CHECK(won_points BETWEEN 0 AND 10000)
      );
      CREATE TABLE IF NOT EXISTS competition_resets (
        id INTEGER PRIMARY KEY,
        admin TEXT NOT NULL,
        created_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS game_sessions (
        id TEXT PRIMARY KEY NOT NULL,
        game_id INTEGER NOT NULL REFERENCES games(id),
        department_id INTEGER NOT NULL REFERENCES departments(id),
        period INTEGER NOT NULL,
        started_at INTEGER NOT NULL,
        expires_at INTEGER NOT NULL,
        completed_points INTEGER NOT NULL,
        won_points INTEGER NOT NULL,
        outcome TEXT CHECK(outcome IN ('completed','won','abandoned')),
        points INTEGER,
        ended_at INTEGER,
        CHECK(
          (outcome IS NULL AND points IS NULL AND ended_at IS NULL)
          OR (outcome IS NOT NULL AND ended_at IS NOT NULL AND points IS NOT NULL
            AND points = CASE outcome WHEN 'won' THEN won_points
                WHEN 'completed' THEN completed_points ELSE 0 END)
        )
      );
      CREATE TABLE IF NOT EXISTS point_adjustments (
        id INTEGER PRIMARY KEY,
        department_id INTEGER NOT NULL REFERENCES departments(id),
        period INTEGER NOT NULL,
        points INTEGER NOT NULL CHECK(points <> 0),
        admin TEXT NOT NULL,
        reason TEXT NOT NULL,
        created_at INTEGER NOT NULL
      );
      CREATE INDEX IF NOT EXISTS session_scores ON game_sessions(period, department_id)
        WHERE outcome IN ('completed','won');
      CREATE INDEX IF NOT EXISTS session_pending ON game_sessions(expires_at) WHERE outcome IS NULL;
      CREATE INDEX IF NOT EXISTS adjustment_scores ON point_adjustments(period, department_id);
      COMMIT;
    `);
  } catch (error) {
    db.exec('ROLLBACK');
    throw error;
  }
}
