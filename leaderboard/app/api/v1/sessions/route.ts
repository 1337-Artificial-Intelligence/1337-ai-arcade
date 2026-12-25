import { store } from '@/lib/db';
import { gameRequest } from '@/lib/game-api';

export function POST(request: Request) {
  return gameRequest(store().competition, request);
}
