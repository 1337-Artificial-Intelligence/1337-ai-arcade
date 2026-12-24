import { store } from '@/lib/db';
import { gameRequest } from '@/lib/game-api';

export async function POST(request: Request, context: { params: Promise<{ id: string }> }) {
  const { id } = await context.params;
  return gameRequest(store().competition, request, id);
}
