import { test } from 'node:test';
import assert from 'node:assert/strict';
import { openStore } from '../lib/db.ts';
import { checkCredentials, makeSession, readSession, sameOrigin } from '../lib/auth.ts';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
function setup() { const s = openStore(':memory:'); s.mutate('participant.save', { name: 'Private Name', nickname: 'Fox', active: true }, 'alice'); s.mutate('participant.save', { name: 'Other', nickname: 'Byte', active: true }, 'alice'); s.mutate('challenge.save', { name: 'Game', description: '', completed_points: 50, won_points: 100, lost_points: 5, active: true }, 'alice'); return s; }
test('rules, totals, rankings, private names, shared ties', () => { const s = setup(); assert.equal(s.leaderboard()[0].rank, 1); assert.equal(s.leaderboard()[1].rank, 1); s.mutate('result.record', { participant_id: 1, challenge_id: 1, status: 'won' }, 'alice'); assert.equal(s.leaderboard()[0].total, 100); assert.equal(s.leaderboard()[0].completed, 1); assert.equal(s.leaderboard()[0].won, 1); assert.equal(s.leaderboard()[1].rank, 2); assert.equal(s.profile(1).player.name, 'Fox'); assert.ok(!JSON.stringify(s.publicData()).includes('Private Name')); s.db.close(); });
test('duplicate nickname prevented and multiple results per challenge allowed', () => {
  const s = setup();
  assert.throws(() => s.mutate('participant.save', { name: 'Duplicate', nickname: 'fox', active: true }, 'alice'), /already exists/);
  s.mutate('result.record', { participant_id: 1, challenge_id: 1, status: 'completed' }, 'alice');
  s.mutate('result.record', { participant_id: 1, challenge_id: 1, status: 'won' }, 'alice');
  s.mutate('result.record', { participant_id: 2, challenge_id: 1, status: 'won' }, 'alice');
  const board = s.leaderboard();
  assert.equal(board[0].nickname, 'Fox');
  assert.equal(board[0].total, 150);
  assert.equal(board[0].completed, 2);
  assert.equal(board[0].won, 1);
  assert.equal(board[1].nickname, 'Byte');
  assert.equal(board[1].total, 100);
  assert.equal(board[1].won, 1);
  assert.equal(s.history().length, 3);
  s.db.close();
});
test('correction uses result id, optimistic revision, allows deduction, records actor', () => {
  const s = setup();
  s.mutate('result.record', { participant_id: 1, challenge_id: 1, status: 'won' }, 'alice');
  s.mutate('result.record', { participant_id: 1, challenge_id: 1, status: 'won' }, 'alice');
  const b = { id: 1, status: 'lost', revision: 1, points: -5, reason: 'Wrong player' };
  s.mutate('result.correct', b, 'bob');
  assert.throws(() => s.mutate('result.correct', b, 'bob'), /changed/);
  assert.equal(s.history()[0].admin, 'bob');
  assert.equal(s.history()[0].old_points, 100);
  assert.equal(s.profile(1).player.total, 95);
  assert.equal(s.profile(1).player.won, 1);
  s.db.close();
});
test('migrates legacy unique results table while preserving data', async () => {
  const { DatabaseSync } = await import('node:sqlite');
  const dir = mkdtempSync(join(tmpdir(), 'arcade-migrate-'));
  try {
    const dbPath = join(dir, 'legacy.db');
    const legacy = new DatabaseSync(dbPath);
    legacy.exec(`
      PRAGMA foreign_keys=ON;
      CREATE TABLE participants(id INTEGER PRIMARY KEY, name TEXT NOT NULL, nickname TEXT NOT NULL COLLATE NOCASE UNIQUE, active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
      CREATE TABLE challenges(id INTEGER PRIMARY KEY, name TEXT NOT NULL COLLATE NOCASE UNIQUE, description TEXT NOT NULL DEFAULT '', completed_points INTEGER NOT NULL, won_points INTEGER NOT NULL, lost_points INTEGER NOT NULL, active INTEGER NOT NULL DEFAULT 1);
      CREATE TABLE results(id INTEGER PRIMARY KEY, participant_id INTEGER NOT NULL REFERENCES participants(id), challenge_id INTEGER NOT NULL REFERENCES challenges(id), status TEXT NOT NULL CHECK(status IN ('completed','won','lost')), points INTEGER NOT NULL, admin TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, revision INTEGER NOT NULL DEFAULT 1, UNIQUE(participant_id,challenge_id));
      CREATE TABLE history(id INTEGER PRIMARY KEY, result_id INTEGER NOT NULL REFERENCES results(id), participant_id INTEGER NOT NULL REFERENCES participants(id), challenge_id INTEGER NOT NULL REFERENCES challenges(id), old_points INTEGER, new_points INTEGER NOT NULL, old_status TEXT, new_status TEXT NOT NULL, admin TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
      INSERT INTO participants(name, nickname) VALUES('Private', 'Fox');
      INSERT INTO challenges(name, completed_points, won_points, lost_points) VALUES('Game', 50, 100, 0);
      INSERT INTO results(participant_id, challenge_id, status, points, admin, reason) VALUES(1, 1, 'won', 100, 'alice', 'Initial result');
      INSERT INTO history(result_id, participant_id, challenge_id, old_points, new_points, old_status, new_status, admin, reason) VALUES(1, 1, 1, NULL, 100, NULL, 'won', 'alice', 'Initial result');
    `);
    legacy.close();
    const s = openStore(dbPath);
    s.mutate('result.record', { participant_id: 1, challenge_id: 1, status: 'won' }, 'alice');
    assert.equal(s.results().length, 2);
    assert.equal(s.profile(1).player.total, 200);
    assert.equal(s.db.prepare('PRAGMA foreign_key_check').all().length, 0);
    s.db.close();
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
test('disabled challenges cannot get new results and old scores retained', () => { const s = setup(); s.mutate('result.record', { participant_id: 1, challenge_id: 1, status: 'completed' }, 'alice'); s.mutate('challenge.save', { id: 1, name: 'Game', description: '', completed_points: 90, won_points: 300, lost_points: 0, active: false }, 'alice'); assert.throws(() => s.mutate('result.record', { participant_id: 2, challenge_id: 1, status: 'won' }, 'alice'), /enabled/); assert.equal(s.profile(1).player.total, 50); s.mutate('participant.archive', { id: 1 }, 'alice'); assert.equal(s.leaderboard().length, 1); assert.throws(() => s.profile(1), /not found/); s.db.close(); });
test('persistence survives reopening database', () => { const dir = mkdtempSync(join(tmpdir(), 'arcade-')); try {
    let s = openStore(join(dir, 'data.db'));
    s.mutate('participant.save', { name: 'Name', nickname: 'Test', active: true }, 'alice');
    s.db.close();
    s = openStore(join(dir, 'data.db'));
    assert.equal(s.participants()[0].nickname, 'Test');
    s.db.close();
}
finally {
    rmSync(dir, { recursive: true, force: true });
} });
test('invalid input rejected and public profile excludes admin fields', () => { const s = setup(); assert.throws(() => s.mutate('result.record', { participant_id: 1, challenge_id: 1, status: 'invalid' }, 'alice'), /Invalid/); s.mutate('result.record', { participant_id: 1, challenge_id: 1, status: 'won' }, 'alice'); assert.ok(!JSON.stringify(s.profile(1)).includes('alice')); s.db.close(); });
test('session signing, identity, credential checks and origin validation', () => { process.env.SESSION_SECRET = 'test-secret-at-least-thirty-two-characters'; process.env.ADMIN_ACCOUNTS = JSON.stringify({ alice: 'long-password-123' }); process.env.APP_ORIGIN = 'https://arcade.example'; assert.equal(checkCredentials('alice', 'long-password-123'), true); assert.equal(checkCredentials('alice', 'bad'), false); assert.equal(checkCredentials('toString', 'long-password-123'), false); const token = makeSession('alice'); assert.equal(readSession(token), 'alice'); assert.equal(readSession(token + 'x'), null); assert.equal(sameOrigin(new Request('https://arcade.example', { headers: { origin: 'https://arcade.example' } })), true); assert.equal(sameOrigin(new Request('https://arcade.example', { headers: { origin: 'https://evil.example' } })), false); });
