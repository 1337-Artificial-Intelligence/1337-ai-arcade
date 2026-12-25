import { createHash, randomBytes, randomUUID } from 'node:crypto';
import type { DatabaseSync } from 'node:sqlite';
import { migrateCompetition } from './competition-schema.ts';
import { rankingStream } from './ranking-stream.ts';
import { fail, flag, id, num, str } from './validation.ts';
import type { Department, Ranking, Game, SessionRecord, Adjustment } from './types.ts';

const lifetime = 60 * 60 * 1000;
const currentPeriod = '(SELECT COALESCE(MAX(id), 0) FROM competition_resets)';
const gameFields = 'id, name, active, completed_points AS completedPoints, won_points AS wonPoints';

function digest(key: string) {
  return createHash('sha256').update(key).digest('hex');
}

function fields(body: Record<string, unknown>, allowed: string[]) {
  if (Object.keys(body).some(field => !allowed.includes(field))) fail('Unknown field.');
}

export function createCompetition(db: DatabaseSync) {
  migrateCompetition(db);

  function departments() {
    return db.prepare('SELECT id, name FROM departments WHERE active=1 ORDER BY name')
      .all() as Pick<Department, 'id' | 'name'>[];
  }

  function rankings() {
    return db.prepare(`
      WITH awards AS (
        SELECT department_id, SUM(points) AS points, COUNT(*) AS completed, SUM(outcome='won') AS won
        FROM game_sessions WHERE period=${currentPeriod} AND outcome IN ('completed','won')
        GROUP BY department_id
      ), adjustments AS (
        SELECT department_id, SUM(points) AS points FROM point_adjustments
        WHERE period=${currentPeriod} GROUP BY department_id
      ), totals AS (
        SELECT d.id, d.name, COALESCE(a.points,0) + COALESCE(p.points,0) AS points,
          COALESCE(a.completed,0) AS completed, COALESCE(a.won,0) AS won
        FROM departments d
        LEFT JOIN awards a ON a.department_id=d.id
        LEFT JOIN adjustments p ON p.department_id=d.id
        WHERE d.active=1
      )
      SELECT *, RANK() OVER (ORDER BY points DESC) AS rank FROM totals
      ORDER BY points DESC, name COLLATE NOCASE, id
    `).all().map(row => ({ ...row })) as Ranking[];
  }

  const live = rankingStream(db, rankings);

  function settings() {
    return {
      departments: db.prepare('SELECT id, name, active FROM departments ORDER BY active DESC, name').all() as Department[],
      games: db.prepare(`SELECT ${gameFields} FROM games ORDER BY active DESC, name`).all() as Game[],
      rankings: rankings(),
    };
  }

  function history(view: 'sessions', page: number): SessionRecord[];
  function history(view: 'adjustments', page: number): Adjustment[];
  function history(view: 'sessions' | 'adjustments', page: number) {
    const offset = num(page, 'Page', 0, 1000000) * 50;
    if (view === 'sessions') {
      const now = Date.now();
      return db.prepare(`
        SELECT s.id, d.name AS department, g.name AS game, s.period, s.started_at AS startedAt,
          COALESCE(s.outcome, CASE WHEN s.expires_at<=? THEN 'expired' ELSE 'active' END) AS outcome,
          s.points, COALESCE(s.ended_at, CASE WHEN s.expires_at<=? THEN s.expires_at END) AS endedAt
        FROM game_sessions s JOIN departments d ON d.id=s.department_id JOIN games g ON g.id=s.game_id
        ORDER BY s.rowid DESC LIMIT 51 OFFSET ?
      `).all(now, now, offset) as SessionRecord[];
    }
    return db.prepare(`
      SELECT a.id, d.name AS department, a.points, a.reason, a.admin, a.created_at AS createdAt, a.period
      FROM point_adjustments a JOIN departments d ON d.id=a.department_id
      UNION ALL
      SELECT id, NULL, NULL, 'Competition reset', admin, created_at, id FROM competition_resets
      ORDER BY createdAt DESC, period DESC, id DESC LIMIT 51 OFFSET ?
    `).all(offset) as Adjustment[];
  }

  function transaction<T>(work: () => T) {
    db.exec('BEGIN IMMEDIATE');
    try {
      const result = work();
      db.exec('COMMIT');
      return result;
    } catch (error) {
      db.exec('ROLLBACK');
      if (error instanceof Error && error.message.includes('UNIQUE constraint failed')) {
        fail('This name is already in use.', 409);
      }
      throw error;
    }
  }

  function authenticate(key: string) {
    if (!/^[a-f0-9]{64}$/.test(key)) return fail('Invalid game key.', 401);
    const game = db.prepare(`SELECT ${gameFields} FROM games WHERE key_hash=? AND active=1`)
      .get(digest(key)) as Game | undefined;
    if (!game) return fail('Invalid game key.', 401);
    return game;
  }

  function start(key: string, departmentId: unknown) {
    return transaction(() => {
      const game = authenticate(key);
      const department = id(departmentId);
      if (!db.prepare('SELECT id FROM departments WHERE id=? AND active=1').get(department)) {
        return fail('Department unavailable.', 404);
      }
      const sessionId = randomUUID();
      const now = Date.now();
      const expiresAt = now + lifetime;
      db.prepare(`
        INSERT INTO game_sessions(id, game_id, department_id, period, started_at, expires_at, completed_points, won_points)
        VALUES(?,?,?,${currentPeriod},?,?,?,?)
      `).run(sessionId, game.id, department, now, expiresAt, game.completedPoints, game.wonPoints);
      return { sessionId, gameId: game.id, departmentId: department, expiresAt };
    });
  }

  function finish(key: string, sessionId: string, outcome: unknown) {
    if (!/^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/.test(sessionId)) {
      return fail('Invalid session ID.');
    }
    if (outcome !== 'completed' && outcome !== 'won' && outcome !== 'abandoned') {
      return fail('Invalid outcome.');
    }
    const result = transaction(() => {
      const game = authenticate(key);
      const session = db.prepare(`
        SELECT department_id, expires_at, outcome, points, won_points, completed_points
        FROM game_sessions WHERE id=? AND game_id=?
      `).get(sessionId, game.id);
      if (!session) return fail('Session not found.', 404);
      if (session.outcome !== null && session.outcome !== outcome) {
        return fail('Session already closed.', 409);
      }
      let points = session.points as number | null;
      if (points === null) {
        const now = Date.now();
        if (now >= Number(session.expires_at)) return fail('Session expired.', 410);
        points = outcome === 'won' ? Number(session.won_points)
          : outcome === 'completed' ? Number(session.completed_points) : 0;
        db.prepare('UPDATE game_sessions SET outcome=?, points=?, ended_at=? WHERE id=? AND outcome IS NULL')
          .run(outcome, points, now, sessionId);
      }
      return { sessionId, gameId: game.id, departmentId: Number(session.department_id), outcome, points };
    });
    if (outcome !== 'abandoned') live.publish();
    return result;
  }

  function mutate(action: string, body: Record<string, unknown>, admin: string): { key?: string; gameId?: number } {
    const result = transaction(() => {
      const now = Date.now();
      switch (action) {
        case 'department.save': {
          fields(body, ['action', 'id', 'name', 'active']);
          const name = str(body.name, 'Department name');
          const active = flag(body.active);
          if (body.id === undefined) {
            db.prepare('INSERT INTO departments(name, active) VALUES(?,?)').run(name, active);
          } else if (!db.prepare('UPDATE departments SET name=?, active=? WHERE id=?').run(name, active, id(body.id)).changes) {
            return fail('Department not found.', 404);
          }
          return {};
        }
        case 'game.save': {
          fields(body, ['action', 'id', 'name', 'active', 'completedPoints', 'wonPoints']);
          const name = str(body.name, 'Game name');
          const active = flag(body.active);
          const completed = num(body.completedPoints, 'Completion points', 0, 10000);
          const won = num(body.wonPoints, 'Victory points', 0, 10000);
          if (body.id === undefined) {
            const key = randomBytes(32).toString('hex');
            const created = db.prepare(`
              INSERT INTO games(name, active, completed_points, won_points, key_hash) VALUES(?,?,?,?,?)
            `).run(name, active, completed, won, digest(key));
            return { key, gameId: Number(created.lastInsertRowid) };
          }
          const changed = db.prepare(`
            UPDATE games SET name=?, active=?, completed_points=?, won_points=? WHERE id=?
          `).run(name, active, completed, won, id(body.id));
          if (!changed.changes) return fail('Game not found.', 404);
          return {};
        }
        case 'game.rotate': {
          fields(body, ['action', 'id']);
          const gameId = id(body.id);
          const key = randomBytes(32).toString('hex');
          if (!db.prepare('UPDATE games SET key_hash=? WHERE id=?').run(digest(key), gameId).changes) {
            return fail('Game not found.', 404);
          }
          return { key, gameId };
        }
        case 'points.adjust': {
          fields(body, ['action', 'departmentId', 'points', 'reason']);
          const department = id(body.departmentId);
          const points = num(body.points, 'Points', -10000, 10000);
          if (!points) return fail('Points must be nonzero.');
          if (!db.prepare('SELECT id FROM departments WHERE id=?').get(department)) {
            return fail('Department not found.', 404);
          }
          db.prepare(`
            INSERT INTO point_adjustments(department_id, period, points, admin, reason, created_at)
            VALUES(?,${currentPeriod},?,?,?,?)
          `).run(department, points, admin, str(body.reason, 'Reason', 500), now);
          return {};
        }
        case 'competition.reset': {
          fields(body, ['action', 'confirm']);
          if (body.confirm !== 'RESET') return fail('Type RESET to confirm.');
          db.prepare(`
            UPDATE game_sessions SET outcome='abandoned', points=0, ended_at=?
            WHERE outcome IS NULL AND expires_at>?
          `).run(now, now);
          db.prepare('INSERT INTO competition_resets(admin, created_at) VALUES(?,?)').run(admin, now);
          return {};
        }
        default: return fail('Unknown action.');
      }
    });
    if (action !== 'game.save' && action !== 'game.rotate') live.publish();
    return result;
  }

  return { departments, rankings, settings, history, start, finish, mutate, stream: live.stream };
}

export type CompetitionStore = ReturnType<typeof createCompetition>;
