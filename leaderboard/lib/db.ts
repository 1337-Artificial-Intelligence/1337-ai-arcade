import { DatabaseSync } from 'node:sqlite';
import { mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import type { Participant, Challenge, Result, Player, History, Status } from './types.ts';
export class InputError extends Error {
  status: number;

  constructor(message: string, status = 400) {
    super(message);
    this.status = status;
  }
}

function fail(message: string, status = 400): never {
  throw new InputError(message, status);
}

function str(value: unknown, label: string, max = 80, optional = false): string {
  if (typeof value !== 'string') return fail(`${label} is required.`);
  const text = value.trim();
  if ((!optional && !text) || text.length > max) {
    return fail(`${label} must be ${optional ? 'at most' : 'between 1 and'} ${max} characters.`);
  }
  return text;
}

function num(value: unknown, label: string, min = 0, max = 1000000): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < min || value > max) {
    return fail(`${label} must be an integer from ${min} to ${max}.`);
  }
  return value;
}

function flag(value: unknown): number {
  if (typeof value !== 'boolean') return fail('Invalid enabled status.');
  return Number(value);
}

function id(value: unknown) {
  return num(value, 'ID', 1, Number.MAX_SAFE_INTEGER);
}

function status(value: unknown): Status {
  if (value === 'won' || value === 'completed' || value === 'lost') return value;
  return fail('Invalid challenge result.');
}

export function openStore(path = process.env.DATABASE_PATH || './data/arcade.sqlite') {
  if (path !== ':memory:')
    mkdirSync(dirname(path), { recursive: true });
  const db = new DatabaseSync(path);
  db.exec(`PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000; PRAGMA journal_mode=WAL;
 CREATE TABLE IF NOT EXISTS participants(id INTEGER PRIMARY KEY, name TEXT NOT NULL, nickname TEXT NOT NULL COLLATE NOCASE UNIQUE, active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
 CREATE TABLE IF NOT EXISTS challenges(id INTEGER PRIMARY KEY, name TEXT NOT NULL COLLATE NOCASE UNIQUE, description TEXT NOT NULL DEFAULT '', completed_points INTEGER NOT NULL, won_points INTEGER NOT NULL, lost_points INTEGER NOT NULL, active INTEGER NOT NULL DEFAULT 1);
 CREATE TABLE IF NOT EXISTS results(id INTEGER PRIMARY KEY, participant_id INTEGER NOT NULL REFERENCES participants(id), challenge_id INTEGER NOT NULL REFERENCES challenges(id), status TEXT NOT NULL CHECK(status IN ('completed','won','lost')), points INTEGER NOT NULL, admin TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, revision INTEGER NOT NULL DEFAULT 1);
 CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, result_id INTEGER NOT NULL REFERENCES results(id), participant_id INTEGER NOT NULL REFERENCES participants(id), challenge_id INTEGER NOT NULL REFERENCES challenges(id), old_points INTEGER, new_points INTEGER NOT NULL, old_status TEXT, new_status TEXT NOT NULL, admin TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);`);
  // Drop legacy UNIQUE(participant_id, challenge_id) on existing databases so players can record multiple results per game.
  const hasUniqueResult = (db.prepare("PRAGMA index_list('results')").all() as { unique: number }[])
    .some(index => index.unique === 1);
  if (hasUniqueResult) {
    db.exec('PRAGMA foreign_keys=OFF; BEGIN IMMEDIATE;');
    try {
      db.exec(`
        CREATE TABLE results_new(id INTEGER PRIMARY KEY, participant_id INTEGER NOT NULL REFERENCES participants(id), challenge_id INTEGER NOT NULL REFERENCES challenges(id), status TEXT NOT NULL CHECK(status IN ('completed','won','lost')), points INTEGER NOT NULL, admin TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, revision INTEGER NOT NULL DEFAULT 1);
        INSERT INTO results_new(id, participant_id, challenge_id, status, points, admin, reason, updated_at, revision)
        SELECT id, participant_id, challenge_id, status, points, admin, reason, updated_at, revision FROM results;
        DROP TABLE results;
        ALTER TABLE results_new RENAME TO results;
        COMMIT;
      `);
    } catch (e) {
      db.exec('ROLLBACK');
      throw e;
    } finally {
      db.exec('PRAGMA foreign_keys=ON;');
    }
  }
  db.exec('CREATE INDEX IF NOT EXISTS idx_results_participant_challenge ON results(participant_id, challenge_id);');
  function participants() {
    return db.prepare('SELECT * FROM participants ORDER BY active DESC, nickname COLLATE NOCASE').all() as Participant[];
  }

  function challenges() {
    return db.prepare('SELECT * FROM challenges ORDER BY active DESC, name COLLATE NOCASE').all() as Challenge[];
  }

  function results() {
    return db.prepare(`
      SELECT r.*, p.nickname participant_name, c.name challenge_name
      FROM results r
      JOIN participants p ON p.id = r.participant_id
      JOIN challenges c ON c.id = r.challenge_id
      ORDER BY r.updated_at DESC, r.id DESC
    `).all() as Result[];
  }

  function history() {
    return db.prepare('SELECT * FROM history ORDER BY id DESC').all() as History[];
  }

  function leaderboard(): Player[] {
    const rows = db.prepare(`
      SELECT p.id, p.nickname name, p.nickname,
        COALESCE(SUM(r.points), 0) total,
        COALESCE(SUM(CASE WHEN r.status IN ('completed', 'won') THEN 1 ELSE 0 END), 0) completed,
        COALESCE(SUM(CASE WHEN r.status = 'won' THEN 1 ELSE 0 END), 0) won,
        COUNT(r.id) played
      FROM participants p
      LEFT JOIN results r ON r.participant_id = p.id
      WHERE p.active = 1
      GROUP BY p.id
      ORDER BY total DESC, p.nickname COLLATE NOCASE, p.id
    `).all() as Omit<Player, 'rank'>[];

    const players: Player[] = [];
    let rank = 0;
    for (let i = 0; i < rows.length; i++) {
      if (i === 0 || rows[i].total !== rows[i - 1].total) rank = i + 1;
      players.push({ ...rows[i], rank });
    }
    return players;
  }

  function publicData() {
    return {
      players: leaderboard(),
      challenges: challenges().filter(challenge => challenge.active),
      updatedAt: new Date().toISOString(),
    };
  }

  function profile(participantId: unknown) {
    const player = leaderboard().find(player => player.id === id(participantId));
    if (!player) return fail('Participant not found.', 404);

    const results = db.prepare(`
      SELECT r.id, r.challenge_id, c.name challenge_name, r.status, r.points, r.updated_at
      FROM results r
      JOIN challenges c ON c.id = r.challenge_id
      WHERE r.participant_id = ?
      ORDER BY r.updated_at DESC, r.id DESC
    `).all(player.id);
    return { player, results };
  }

  function mutate(action: string, b: Record<string, unknown>, admin: string) {
    try {
      if (action === 'participant.save') {
        const name = str(b.name, 'Name');
        const nickname = str(b.nickname, 'Nickname', 40);
        const active = flag(b.active);
        if (b.id != null) {
          if (!db.prepare('UPDATE participants SET name=?,nickname=?,active=? WHERE id=?').run(name, nickname, active, id(b.id)).changes)
            fail('Participant not found.', 404);
        }
        else
          db.prepare('INSERT INTO participants(name,nickname,active) VALUES(?,?,?)').run(name, nickname, active);
      }
      else if (action === 'participant.archive') {
        if (!db.prepare('UPDATE participants SET active=0 WHERE id=?').run(id(b.id)).changes)
          fail('Participant not found.', 404);
      }
      else if (action === 'challenge.save') {
        const values = [str(b.name, 'Challenge name'), str(b.description, 'Description', 500, true), num(b.completed_points, 'Completion points', 0, 10000), num(b.won_points, 'Win points', 0, 10000), num(b.lost_points, 'Loss points', 0, 10000), flag(b.active)] as const;
        if (b.id != null) {
          if (!db.prepare('UPDATE challenges SET name=?,description=?,completed_points=?,won_points=?,lost_points=?,active=? WHERE id=?').run(...values, id(b.id)).changes)
            fail('Challenge not found.', 404);
        }
        else
          db.prepare('INSERT INTO challenges(name,description,completed_points,won_points,lost_points,active) VALUES(?,?,?,?,?,?)').run(...values);
      }
      else if (action === 'result.record' || action === 'result.correct') {
        db.exec('BEGIN IMMEDIATE');
        try {
          const s = status(b.status);
          let rid: number;
          let pid: number;
          let cid: number;
          let old: Result | undefined;
          let points: number;
          let reason: string;
          if (action === 'result.record') {
            pid = id(b.participant_id);
            cid = id(b.challenge_id);
            const p = db.prepare('SELECT * FROM participants WHERE id=?').get(pid) as Participant | undefined;
            const c = db.prepare('SELECT * FROM challenges WHERE id=?').get(cid) as Challenge | undefined;
            if (!p || !c)
              return fail('Participant or challenge not found.', 404);
            if (!p.active || !c.active)
              return fail('Participant and challenge must be enabled.');
            points = c[`${s}_points`];
            reason = 'Initial result';
            rid = Number(db.prepare('INSERT INTO results(participant_id,challenge_id,status,points,admin,reason) VALUES(?,?,?,?,?,?)').run(pid, cid, s, points, admin, reason).lastInsertRowid);
          }
          else {
            rid = id(b.id);
            old = db.prepare('SELECT * FROM results WHERE id=?').get(rid) as Result | undefined;
            if (!old)
              return fail('Result not found.', 404);
            if (old.revision !== num(b.revision, 'Revision', 1, Number.MAX_SAFE_INTEGER))
              return fail('Result changed. Refresh before correcting.', 409);
            pid = old.participant_id;
            cid = old.challenge_id;
            points = num(b.points, 'Corrected total points', -10000, 10000);
            reason = str(b.reason, 'Correction reason', 500);
            db.prepare('UPDATE results SET status=?,points=?,admin=?,reason=?,revision=revision+1,updated_at=CURRENT_TIMESTAMP WHERE id=?').run(s, points, admin, reason, rid);
          }
          db.prepare('INSERT INTO history(result_id,participant_id,challenge_id,old_points,new_points,old_status,new_status,admin,reason) VALUES(?,?,?,?,?,?,?,?,?)').run(rid, pid, cid, old?.points ?? null, points, old?.status ?? null, s, admin, reason);
          db.exec('COMMIT');
        }
        catch (e) {
          db.exec('ROLLBACK');
          throw e;
        }
      }
      else
        fail('Unknown action.');
    }
    catch (e) {
      if (e instanceof Error && e.message.includes('UNIQUE constraint failed'))
        fail('This nickname or challenge already exists.', 409);
      throw e;
    }
  }
  return { db, participants, challenges, results, history, leaderboard, publicData, profile, mutate };
}
let singleton: ReturnType<typeof openStore> | undefined;
export function store() {
  if (!singleton) singleton = openStore();
  return singleton;
}
