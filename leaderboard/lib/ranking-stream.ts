import type { DatabaseSync } from 'node:sqlite';
import type { Ranking } from './types.ts';

// Share a single snapshot across viewers. Check for commits from other processes
// as well as local writes, and keep idle connections open through proxies.
export function rankingStream(db: DatabaseSync, rankings: () => Ranking[]) {
  const clients = new Map<ReadableStreamDefaultController<Uint8Array>, () => void>();
  const encoder = new TextEncoder();
  let timer: ReturnType<typeof setInterval> | undefined;
  let snapshot = '';
  let lastSent = 0;

  // SQLite changes this value for commits on other connections only.
  const version = db.prepare('PRAGMA data_version');
  let lastVersion: number | undefined;

  function publish(localWrite = false) {
    if (!clients.size) return;
    try {
      const currentVersion = Number(version.get()?.data_version);
      const next = localWrite || lastVersion !== currentVersion
        ? JSON.stringify({ rankings: rankings() })
        : snapshot;
      lastVersion = currentVersion;
      const changed = next !== snapshot;
      if (!changed && Date.now() - lastSent < 15000) return;
      snapshot = next;
      lastSent = Date.now();
      const message = encoder.encode(changed ? `data: ${snapshot}\n\n` : ': keep-alive\n\n');
      for (const client of clients.keys()) {
        if ((client.desiredSize ?? 0) <= 0) drop(client, new Error('Slow connection'));
        else client.enqueue(message);
      }
    } catch (error) {
      for (const client of clients.keys()) drop(client, error);
    }
  }

  function drop(client: ReadableStreamDefaultController<Uint8Array>, error: unknown) {
    clients.get(client)?.();
    client.error(error);
  }

  function stream(signal: AbortSignal) {
    let client: ReadableStreamDefaultController<Uint8Array>;
    function disconnect() {
      signal.removeEventListener('abort', abort);
      clients.delete(client);
      if (!clients.size) {
        clearInterval(timer);
        timer = undefined;
        snapshot = '';
        lastVersion = undefined;
      }
    }
    function abort() {
      disconnect();
      client.close();
    }

    return new ReadableStream<Uint8Array>({
      start(controller) {
        client = controller;
        if (signal.aborted) return controller.close();
        if (clients.size >= 200) throw new Error('Too many viewers');
        publish();
        if (!snapshot) {
          lastVersion = Number(version.get()?.data_version);
          snapshot = JSON.stringify({ rankings: rankings() });
        }
        controller.enqueue(encoder.encode(`data: ${snapshot}\n\n`));
        clients.set(controller, disconnect);
        signal.addEventListener('abort', abort, { once: true });
        if (!timer) timer = setInterval(publish, 1000);
      },
      cancel: disconnect,
    }, { highWaterMark: 8 });
  }
  return { stream, publish: () => publish(true) };
}
