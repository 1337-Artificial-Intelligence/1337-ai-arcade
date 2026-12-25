import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Worker } from 'node:worker_threads';
import { openStore, InputError } from '../lib/db.ts';
import { gameRequest } from '../lib/game-api.ts';

function setup(path = ':memory:') {
  const store = openStore(path);
  const { competition: c } = store;
  const save = (action: string, body: Record<string, unknown>) => c.mutate(action, body, 'alice');
  save('department.save', { name: 'Design', active: true });
  save('department.save', { name: 'Science', active: true });
  const game = { name: 'Pong', active: true, completedPoints: 5, wonPoints: 12 };
  const { key } = save('game.save', game);
  const other = save('game.save', { ...game, name: 'Chess' }).key;
  assert.ok(key && other);
  return { store, c, save, key, other, game };
}

function fails(status: number) {
  return (error: unknown) => error instanceof InputError && error.status === status;
}

test('session owns the department and scoring rules, with one terminal award', () => {
  const { store, c, save, game, key, other } = setup();
  const { sessionId } = c.start(key, 1);
  save('game.save', { ...game, id: 1, wonPoints: 90 });
  assert.throws(() => c.finish(other, sessionId, 'won'), fails(404));
  const result = c.finish(key, sessionId, 'won');
  assert.equal(result.points, 12);
  assert.deepEqual(c.finish(key, sessionId, 'won'), result);
  assert.throws(() => c.finish(key, sessionId, 'completed'), fails(409));
  c.finish(key, c.start(key, 2).sessionId, 'completed');
  c.finish(key, c.start(key, 2).sessionId, 'abandoned');
  assert.deepEqual(c.rankings(), [
    { id: 1, name: 'Design', rank: 1, points: 12, completed: 1, won: 1 },
    { id: 2, name: 'Science', rank: 2, points: 5, completed: 1, won: 0 },
  ]);
  store.db.close();
});

test('invalid requests and credentials cannot change scores or session ownership', async () => {
  const { store, c, key } = setup();
  const { sessionId } = c.start(key, 1);
  const post = (body: string, auth = key, id: string = sessionId) => gameRequest(c, new Request('http://localhost', {
    method: 'POST', headers: { authorization: 'Bearer ' + auth, 'content-type': 'application/json' }, body,
  }), id);
  for (const body of ['{', '[]', 'null', '{"outcome":"lost"}', '{"outcome":"won","points":200}', '{"outcome":"won","departmentId":2}']) {
    assert.equal((await post(body)).status, 400);
  }
  assert.equal((await post('{"outcome":"won"}', 'bad')).status, 401);
  assert.equal((await post('{"outcome":"won"}', key, 'bad')).status, 400);
  assert.equal((await post(' '.repeat(5000))).status, 413);
  assert.equal(c.rankings()[0].points, 0);
  assert.equal((await post('{"outcome":"won"}')).status, 200);
  store.db.close();
});

test('expiry, disabling and rotation isolate games and preserve history', () => {
  const { store, c, key, other, save, game } = setup();
  const expired = c.start(key, 1).sessionId;
  store.db.prepare('UPDATE game_sessions SET expires_at=0 WHERE id=?').run(expired);
  assert.throws(() => c.finish(key, expired, 'won'), fails(410));
  assert.equal(c.history('sessions', 0)[0].outcome, 'expired');
  const pending = c.start(key, 1).sessionId;
  const rotated = save('game.rotate', { id: 1 }).key!;
  assert.throws(() => c.start(key, 1), fails(401));
  save('game.save', { ...game, id: 1, active: false });
  assert.throws(() => c.finish(rotated, pending, 'won'), fails(401));
  c.finish(other, c.start(other, 1).sessionId, 'won');
  save('department.save', { id: 1, name: 'Design', active: false });
  assert.throws(() => c.start(other, 1), fails(404));
  assert.equal(c.rankings().length, 1);
  save('department.save', { id: 1, name: 'Design', active: true });
  assert.equal(c.rankings()[0].points, 12);
  assert.ok(!JSON.stringify(c.settings()).includes(rotated));
  store.db.close();
});

test('signed adjustments and confirmed reset preserve audit and close pending sessions', () => {
  const { store, c, save, key } = setup();
  const pending = c.start(key, 1).sessionId;
  const done = c.start(key, 1).sessionId;
  c.finish(key, done, 'won');
  for (const points of [10, -4]) save('points.adjust', { departmentId: 1, points, reason: 'Correction' });
  assert.equal(c.rankings()[0].points, 18);
  assert.throws(() => save('competition.reset', {}), fails(400));
  save('competition.reset', { confirm: 'RESET' });
  assert.throws(() => c.finish(key, pending, 'won'), fails(409));
  c.finish(key, done, 'won');
  assert.equal(c.rankings()[0].points, 0);
  assert.equal(c.rankings()[0].completed, 0);
  assert.equal(c.history('adjustments', 0).length, 3);
  assert.equal(c.history('sessions', 0).length, 2);
  store.db.close();
});

for (const outcomes of [['won', 'completed'], ['won', 'won']]) {
  test(`concurrent submissions from two SQLite connections with outcomes ${outcomes.join(' and ')}`, async t => {
    const dir = mkdtempSync(join(tmpdir(), 'competition-'));
    const path = join(dir, 'test.db');
    const { store, c, key } = setup(path);
    t.after(() => { store.db.close(); rmSync(dir, { recursive: true, force: true }); });
    const sessionId = c.start(key, 1).sessionId;
    const barrier = new SharedArrayBuffer(4);
    const results = await Promise.all(outcomes.map(outcome => new Promise<number>((resolve, reject) => {
      const worker = new Worker(`
        import { workerData, parentPort } from 'node:worker_threads';
        import { openStore } from ${JSON.stringify(new URL('../lib/db.ts', import.meta.url).href)};
        const { path, key, sessionId, outcome, barrier } = workerData;
        const store = openStore(path);
        const gate = new Int32Array(barrier);
        if (Atomics.add(gate, 0, 1) === 0) Atomics.wait(gate, 0, 1, 5000);
        else Atomics.notify(gate, 0);
        try { parentPort.postMessage(store.competition.finish(key, sessionId, outcome).points); }
        catch (error) { parentPort.postMessage(error.status); }
        finally { store.db.close(); }
      `, { eval: true, workerData: { path, key, sessionId, outcome, barrier } });
      worker.on('message', resolve);
      worker.on('error', reject);
    })));
    if (outcomes[0] === outcomes[1]) assert.deepEqual(results, [12, 12]);
    else assert.ok(results.includes(409));
    assert.equal(c.rankings()[0].points, results.find(value => value !== 409));
    assert.equal(c.rankings()[0].completed, 1);
  });
}

test('live stream delivers initial, result and adjustment snapshots and stops on disconnect', async () => {
  const { store, c, key, save } = setup();
  const controller = new AbortController();
  const reader = c.stream(controller.signal).getReader();
  async function points() {
    const { value } = await reader.read();
    return JSON.parse(new TextDecoder().decode(value).slice(6)).rankings[0].points;
  }
  try {
    assert.equal(await points(), 0);
    c.finish(key, c.start(key, 1).sessionId, 'won');
    assert.equal(await points(), 12);
    save('points.adjust', { departmentId: 1, points: -3, reason: 'Correction' });
    assert.equal(await points(), 9);
    controller.abort();
    assert.equal((await reader.read()).done, true);
  } finally {
    controller.abort();
    store.db.close();
  }
});

test('persisted sessions, adjustments, game keys and shared ranks survive a restart', t => {
  const dir = mkdtempSync(join(tmpdir(), 'competition-restart-'));
  const path = join(dir, 'test.db');
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const { store, c, key, save } = setup(path);
  const { sessionId } = c.start(key, 1);
  save('points.adjust', { departmentId: 2, points: 5, reason: 'Bonus' });
  store.db.close();
  const reopened = openStore(path);
  t.after(() => reopened.db.close());
  const result = reopened.competition.finish(key, sessionId, 'completed');
  assert.equal(result.points, 5);
  assert.deepEqual(reopened.competition.rankings().map(row => row.rank), [1, 1]);
  assert.equal(reopened.competition.history('adjustments', 0)[0].admin, 'alice');
  assert.equal(reopened.db.prepare('PRAGMA foreign_key_check').all().length, 0);
});

test('rankings stream picks up commits from another process and sends a fresh snapshot on reconnect', { timeout: 5000 }, async t => {
  const dir = mkdtempSync(join(tmpdir(), 'competition-live-'));
  const path = join(dir, 'test.db');
  const { store, c, key } = setup(path);
  const writer = openStore(path);
  const controller = new AbortController();
  t.after(() => {
    controller.abort();
    writer.db.close();
    store.db.close();
    rmSync(dir, { recursive: true, force: true });
  });
  const reader = c.stream(controller.signal).getReader();
  await reader.read();
  const session = writer.competition.start(key, 1);
  writer.competition.finish(key, session.sessionId, 'won');
  const next = await reader.read();
  assert.match(new TextDecoder().decode(next.value), /"points":12/);
  await reader.cancel();
  const reconnected = c.stream(controller.signal).getReader();
  assert.deepEqual((await reconnected.read()).value, next.value);
});

test('registration validates the request and never returns the game key', async t => {
  const { store, c, key } = setup();
  t.after(() => store.db.close());
  const start = (body: unknown, type = 'application/json') => gameRequest(c, new Request('http://localhost', {
    method: 'POST', headers: { authorization: 'Bearer ' + key, 'content-type': type }, body: JSON.stringify(body),
  }));
  for (const departmentId of ['1', 0, null, 1.5, -1]) {
    assert.equal((await start({ departmentId })).status, 400);
  }
  assert.equal((await start({ departmentId: 99 })).status, 404);
  assert.equal((await start({ departmentId: 1, gameId: 2 })).status, 400);
  assert.equal((await start({ departmentId: 1 }, 'text/plain')).status, 415);
  const response = await start({ departmentId: 1 });
  assert.equal(response.status, 201);
  assert.equal(response.headers.get('cache-control'), 'no-store');
  const session = await response.json();
  assert.equal(session.gameId, 1);
  assert.ok(session.expiresAt > Date.now());
  assert.ok(!JSON.stringify(session).includes(key));
  assert.equal(c.history('sessions', 0).length, 1);
});
