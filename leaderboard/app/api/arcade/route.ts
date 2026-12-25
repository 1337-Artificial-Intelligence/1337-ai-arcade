import { NextRequest, NextResponse } from 'next/server';
import { readBody } from '@/lib/game-api';
import { store, InputError } from '@/lib/db';
import { checkCredentials, makeSession, readSession, cookieName, cookieOptions, sameOrigin } from '@/lib/auth';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

const attempts = new Map<string, { count: number; until: number }>();
const LOGIN_WINDOW = 15 * 60 * 1000;

function json(data: unknown, status = 200) {
  return NextResponse.json(data, { status, headers: { 'Cache-Control': 'no-store' } });
}

function errorResponse(error: unknown) {
  if (error instanceof InputError) {
    return json({ error: error.message }, error.status);
  }
  console.error(error);
  return json({ error: 'Server error. Check server configuration.' }, 500);
}

function allowedLogin(name: string) {
  const now = Date.now();
  for (const [key, value] of attempts) {
    if (value.until <= now) attempts.delete(key);
  }

  const attempt = attempts.get(name);
  if (attempt && attempt.count >= 8) return false;
  if (attempts.size >= 5000 && !attempt) return false;

  attempts.set(name, {
    count: (attempt?.count || 0) + 1,
    until: attempt?.until || now + LOGIN_WINDOW,
  });
  return true;
}

function login(body: Record<string, unknown>) {
  const name = typeof body.name === 'string' ? body.name.slice(0, 80) : '';
  if (!allowedLogin(name)) {
    return json({ error: 'Too many attempts. Try again later.' }, 429);
  }
  if (!checkCredentials(body.name, body.password)) {
    return json({ error: 'Invalid username or password.' }, 401);
  }

  attempts.delete(name);
  const response = json({ ok: true });
  response.cookies.set(cookieName, makeSession(name), cookieOptions());
  return response;
}

function logout() {
  const response = json({ ok: true });
  response.cookies.set(cookieName, '', { ...cookieOptions(), maxAge: 0 });
  return response;
}

function getAdmin(request: NextRequest) {
  return readSession(request.cookies.get(cookieName)?.value);
}

export async function GET(request: NextRequest) {
  try {
    const view = request.nextUrl.searchParams.get('view');

    if (view === 'admin') {
      const admin = getAdmin(request);
      if (!admin) return json({ error: 'Sign in required.' }, 401);
      const database = store();
      return json({
        admin,
        competition: database.competition.settings(),
        participants: database.participants(),
        challenges: database.challenges(),
        results: database.results(),
        history: database.history(),
      });
    }

    if (view === 'sessions' || view === 'adjustments') {
      if (!getAdmin(request)) return json({ error: 'Sign in required.' }, 401);
      const page = Number(request.nextUrl.searchParams.get('page') ?? 0);
      const competition = store().competition;
      const rows = view === 'sessions'
        ? competition.history('sessions', page)
        : competition.history('adjustments', page);
      return json({ rows: rows.slice(0, 50), more: rows.length > 50 });
    }

    if (view === 'profile') {
      const id = Number(request.nextUrl.searchParams.get('id'));
      if (!Number.isSafeInteger(id) || id < 1) return json({ error: 'Invalid player ID.' }, 400);
      return json(store().profile(id));
    }

    if (view !== null) return json({ error: 'Unknown view.' }, 400);
    return json(store().publicData());
  } catch (error) {
    return errorResponse(error);
  }
}

export async function POST(request: NextRequest) {
  try {
    if (!sameOrigin(request)) return json({ error: 'Invalid request origin.' }, 403);
    const body = await readBody(request, 16000);

    if (body.action === 'login') return login(body);
    if (body.action === 'logout') return logout();

    const admin = getAdmin(request);
    if (!admin) return json({ error: 'Sign in required.' }, 401);
    if (typeof body.action !== 'string') return json({ error: 'Action required.' }, 400);

    if (['department.save', 'game.save', 'game.rotate', 'points.adjust', 'competition.reset'].includes(body.action)) {
      return json({ ok: true, ...store().competition.mutate(body.action, body, admin) });
    }
    store().mutate(body.action, body, admin);
    return json({ ok: true });
  } catch (error) {
    return errorResponse(error);
  }
}
