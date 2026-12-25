import { store } from '@/lib/db';
import { json } from '@/lib/game-api';

export const dynamic = 'force-dynamic';

export function GET() {
  return json({ rankings: store().competition.rankings() });
}
