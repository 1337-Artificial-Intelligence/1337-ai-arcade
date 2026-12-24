import { store } from '@/lib/db';

export const dynamic = 'force-dynamic';

export function GET(request: Request) {
  return new Response(store().competition.stream(request.signal), {
    headers: {
      'Content-Type': 'text/event-stream',
      'Cache-Control': 'no-store, no-transform',
      'X-Accel-Buffering': 'no',
    },
  });
}
