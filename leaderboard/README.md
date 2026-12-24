# 1337 AI Arcade leaderboard

The public display ranks departments across independent games. Players choose a department before playing. The game server reports the outcome and the leaderboard calculates the award.

## Run locally

Use Node.js 22.13 or later. For a new installation, run the following commands from `leaderboard/`.

```sh
npm ci
cp .env.example .env.local
node -e "console.log(require('node:crypto').randomBytes(48).toString('hex'))"
```

Set `SESSION_SECRET` to the generated value. Set `ADMIN_ACCOUNTS` to a JSON object mapping each administrator’s username to a strong password of at least 12 characters. Keep `.env.local` private. Set `APP_ORIGIN` to the exact public origin. Use HTTPS and `COOKIE_SECURE=true` in production.

```sh
npm run dev
```

Open the [leaderboard](http://localhost:3000) and [admin dashboard](http://localhost:3000/admin). For production, run `npm run build` followed by `npm start`. Use a persistent local disk for `DATABASE_PATH` and allow streaming responses through the reverse proxy. Disable response buffering for `/api/v1/rankings/stream`.

## Set up a competition

1. Sign in to the dashboard. Under **Departments**, add each participating department.
2. Under **Games**, register a game and set its completion and victory points. Copy the one-time key into the game server’s secret storage. The dashboard lists the game ID. The key identifies that game on every request.
3. Integrate the [game API](#game-api) below. Each game uses its own key. Registering another game requires no leaderboard code changes.
4. Under **Sessions**, review active, expired and finished sessions. Under **Adjustments**, review signed point changes, reasons, administrators and resets. Use **Refresh** for the latest history.

Edit a department to disable it. It disappears from selection and standings. Sessions already registered can finish, and enabling the department again restores its current-period totals. Disabling a game blocks both registration and result submissions. Rotating its key immediately revokes the previous key. The new key can finish that game’s open sessions before expiry.

Use **Adjust points** to add or deduct 1–10,000 points with a reason. Totals can be negative. **Reset competition** requires typing `RESET`. It closes open sessions as abandoned and starts a new period with zero points, completions and wins across all departments. Both histories retain earlier periods.

## Game API

Use `/api/v1` relative to the leaderboard origin. Public reads require no key. Send both writes from a trusted game server using HTTPS, `Content-Type: application/json` and `Authorization: Bearer <game-key>`. The key is a 64-character hexadecimal secret. The leaderboard stores its SHA-256 digest.

| Method and path | Access | Success |
| --- | --- | --- |
| `GET /departments` | Public | 200, enabled departments |
| `POST /sessions` | Game | 201, new session |
| `POST /sessions/{sessionId}/outcome` | Same game | 200, final award |
| `GET /rankings` | Public | 200, current standings |
| `GET /rankings/stream` | Public | 200, server-sent events |

### Select a department

Fetch `GET /departments` before starting a round. Display the names and retain the selected numeric ID.

```json
{"departments":[{"id":1,"name":"Robotics"},{"id":2,"name":"Science"}]}
```

If the list is empty, wait for an administrator to enable a department. If a selection becomes unavailable, fetch the list again.

### Register the round

Send `POST /sessions` with exactly one field. The game key determines the game ID.

```json
{"departmentId":1}
```

Example response for a game with ID 3

```json
{"sessionId":"0ef2d1bf-75ad-41c7-84d0-85b9cdf41a12","gameId":3,"departmentId":1,"expiresAt":1798128000000}
```

Store the session ID alongside the game’s own round record before starting play. Each registration creates a distinct session. The department and scoring rules are fixed at registration. The deadline is one hour later, expressed as Unix milliseconds. A disconnected round can resume before that deadline. An unfinished session expires automatically and earns zero points.

### Submit one outcome

Send `POST /sessions/0ef2d1bf-75ad-41c7-84d0-85b9cdf41a12/outcome` with exactly one field.

```json
{"outcome":"won"}
```

| Outcome | Award | Completed count | Won count |
| --- | --- | --- | --- |
| `abandoned` | 0 | 0 | 0 |
| `completed` | Completion points | 1 | 0 |
| `won` | Victory points only | 1 | 1 |

For a game configured with 6 completion points and 14 victory points, the response is

```json
{"sessionId":"0ef2d1bf-75ad-41c7-84d0-85b9cdf41a12","gameId":3,"departmentId":1,"outcome":"won","points":14}
```

If the response is lost, retry the same outcome with the same session ID. The server returns the original award without adding points again. A different outcome conflicts with the first accepted result. A retry after a reset can still return the historical award.

### Read standings

`GET /rankings` returns the current period. Equal totals share a rank and the next rank skips the tied positions. Names break ties for display order.

```json
{"rankings":[{"id":1,"name":"Robotics","rank":1,"points":14,"completed":1,"won":1},{"id":2,"name":"Science","rank":2,"points":0,"completed":0,"won":0}]}
```

For live updates, connect to `GET /rankings/stream` with `EventSource` on the leaderboard origin. Each message contains the complete rankings object. Replace the previous snapshot on every message, including after reconnecting. The stream sends an initial snapshot, updates when standings change and periodic keep-alive comments.

### Errors

JSON errors have the shape `{"error":"Session expired."}`. Write bodies must be JSON objects of at most 4 KiB. Extra fields such as `points`, `gameId`, or a replacement department on an outcome are rejected.

| Status | Meaning |
| --- | --- |
| 400 | Invalid JSON, fields, ID or outcome |
| 401 | Missing, invalid, revoked or disabled game key |
| 404 | Unavailable department or session outside the authenticated game |
| 409 | Different outcome already recorded or session closed by reset |
| 410 | Unfinished session expired |
| 413 | Body exceeds the size limit |
| 415 | Expected JSON |
| 500 | Server error. Retry the same result with bounded backoff. |

## Integration example

Use this module on the game server. Set `LEADERBOARD_URL` to the leaderboard origin and `LEADERBOARD_GAME_KEY` to the registered secret. A browser game can call its own server for the department list and round registration. Bind the session ID to the game’s round and verify the outcome on the server. Keep the bearer key and outcome submission logic out of the browser bundle.

```js
const base = new URL('/api/v1/', process.env.LEADERBOARD_URL);
const key = process.env.LEADERBOARD_GAME_KEY;

async function request(path, body) {
  const response = await fetch(new URL(path, base), {
    method: body ? 'POST' : 'GET',
    headers: body ? {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${key}`,
    } : {},
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(5000),
    redirect: 'error',
  });
  const data = await response.json();
  if (!response.ok) throw Object.assign(new Error(data.error), { status: response.status });
  return data;
}

export async function listDepartments() {
  return (await request('departments')).departments;
}

export async function startRound(departmentId) {
  return request('sessions', { departmentId });
}

export async function finishRound(sessionId, outcome) {
  return request(`sessions/${encodeURIComponent(sessionId)}/outcome`, { outcome });
}

export async function currentRankings() {
  return (await request('rankings')).rankings;
}
```

Call `listDepartments()` when the player opens the game. Pass their selection to `startRound(departmentId)`, save the returned session ID, and begin the round. On a verified win call `finishRound(sessionId, 'won')`. Use `'completed'` for a finished challenge without a win and `'abandoned'` for a quit. If the game server loses contact with the player, it can report abandonment or allow the session to expire. During a leaderboard outage, retain outstanding results for retry and avoid registering a replacement session for the same round.

## Storage and verification

Opening the SQLite store runs the additive [competition migration](lib/competition-schema.ts) inside a transaction. It creates departments, games, sessions, adjustments and resets. Existing participant, challenge, result and history records remain available under **Player records**. They have no department assignment, so the new competition starts empty. The existing `npm run seed` populates the original player demo only.

Session awards and adjustments are the source of the standings. SQLite serializes outcome submissions and resets using immediate transactions. The stream uses a shared snapshot per process and checks for commits from other SQLite connections once per second.

Run `npm test` for the store, authentication, API validation, concurrent submissions, expiry, history and live updates. Run `npm run typecheck` and `npm run build` before deployment.
