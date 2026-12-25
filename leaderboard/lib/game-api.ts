import type { CompetitionStore } from './competition.ts';
import { InputError, fail } from './validation.ts';

export function json(data: unknown, status = 200) {
  return Response.json(data, { status, headers: { 'Cache-Control': 'no-store' } });
}

export async function readBody(request: Request, limit: number): Promise<Record<string, unknown>> {
  const type = request.headers.get('content-type')?.split(';')[0].trim().toLowerCase();
  if (type !== 'application/json') return fail('JSON required.', 415);
  const reader = request.body?.getReader();
  if (!reader) return fail('JSON body required.');
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let size = 0;
  let raw = '';
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      size += value.length;
      if (size > limit) {
        await reader.cancel();
        return fail('Request too large.', 413);
      }
      raw += decoder.decode(value, { stream: true });
    }
    const body = JSON.parse(raw + decoder.decode());
    if (!body || typeof body !== 'object' || Array.isArray(body)) return fail('Expected a JSON object.');
    return body;
  } catch (error) {
    if (error instanceof InputError) throw error;
    return fail('Invalid JSON.');
  }
}

export async function gameRequest(competition: CompetitionStore, request: Request, sessionId?: string) {
  try {
    const key = request.headers.get('authorization')?.match(/^Bearer ([a-f0-9]{64})$/i)?.[1];
    if (!key) return fail('Game bearer key required.', 401);
    const body = await readBody(request, 4096);
    const field = sessionId === undefined ? 'departmentId' : 'outcome';
    if (Object.keys(body).length !== 1 || !Object.hasOwn(body, field)) {
      return fail(`Expected only ${field}.`);
    }
    if (sessionId === undefined) return json(competition.start(key, body.departmentId), 201);
    return json(competition.finish(key, sessionId, body.outcome));
  } catch (error) {
    if (error instanceof InputError) return json({ error: error.message }, error.status);
    console.error('Game request failed', error);
    return json({ error: 'Could not process game request.' }, 500);
  }
}
