import { createHmac, createHash, timingSafeEqual, randomBytes } from 'node:crypto';

const SESSION_DURATION = 60 * 60 * 8;
export const cookieName = 'arcade_session';

function getSecret() {
  const secret = process.env.SESSION_SECRET;
  if (!secret || secret.length < 32) {
    throw new Error('SESSION_SECRET must have at least 32 characters.');
  }
  return secret;
}

function getAccounts(): Record<string, string> {
  const accounts = JSON.parse(process.env.ADMIN_ACCOUNTS || '{}');
  if (!accounts || typeof accounts !== 'object' || Array.isArray(accounts)) {
    throw new Error('Invalid ADMIN_ACCOUNTS.');
  }
  return accounts;
}

function digest(value: string) {
  return createHash('sha256').update(value).digest();
}

export function checkCredentials(name: unknown, password: unknown) {
  if (typeof name !== 'string' || typeof password !== 'string') return false;
  if (name.length > 80 || password.length > 512) return false;

  const accounts = getAccounts();
  const value = Object.hasOwn(accounts, name) ? accounts[name] : undefined;
  const configured = typeof value === 'string' && value.length >= 12 && value !== 'replace-this-password';
  const expected = configured ? value : 'invalid-password-placeholder';
  const valid = timingSafeEqual(digest(password), digest(expected));
  return configured && valid;
}

function sign(payload: string) {
  return createHmac('sha256', getSecret()).update(payload).digest('base64url');
}

export function makeSession(name: string) {
  const session = {
    name,
    exp: Math.floor(Date.now() / 1000) + SESSION_DURATION,
    nonce: randomBytes(12).toString('hex'),
  };
  const payload = Buffer.from(JSON.stringify(session)).toString('base64url');
  return `${payload}.${sign(payload)}`;
}

export function readSession(token?: string): string | null {
  if (!token || token.length > 2048) return null;

  try {
    const [payload, signature, extra] = token.split('.');
    if (!payload || !signature || extra) return null;
    if (!timingSafeEqual(digest(signature), digest(sign(payload)))) return null;

    const session = JSON.parse(Buffer.from(payload, 'base64url').toString());
    if (typeof session.name !== 'string' || typeof session.exp !== 'number') return null;
    if (session.exp <= Math.floor(Date.now() / 1000)) return null;
    if (!Object.hasOwn(getAccounts(), session.name)) return null;
    return session.name;
  } catch {
    return null;
  }
}

export function cookieOptions() {
  const secure = process.env.COOKIE_SECURE === 'true' ||
    (process.env.NODE_ENV === 'production' && process.env.COOKIE_SECURE !== 'false');

  return {
    httpOnly: true,
    secure,
    sameSite: 'strict' as const,
    path: '/',
    maxAge: SESSION_DURATION,
  };
}

export function sameOrigin(request: Request) {
  const origin = request.headers.get('origin');
  const allowed = process.env.APP_ORIGIN || new URL(request.url).origin;
  return origin === allowed;
}
