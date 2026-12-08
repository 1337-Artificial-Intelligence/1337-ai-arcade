import type { AdminData, PlayerProfile, PublicData } from '@/lib/types';

export class ApiError extends Error {
  constructor(message: string, public status: number) {
    super(message);
  }
}

async function request<T>(query = '', body?: Record<string, unknown>): Promise<T> {
  let options: RequestInit = { cache: 'no-store' };

  if (body) {
    options = {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    };
  }

  const response = await fetch(`/api/arcade${query}`, options);
  const data = await response.json();

  if (!response.ok) {
    throw new ApiError(data.error || 'Request failed', response.status);
  }

  return data as T;
}

export function getLeaderboard() {
  return request<PublicData>();
}

export function getAdminData() {
  return request<AdminData>('?view=admin');
}

export function getPlayerProfile(id: string) {
  return request<PlayerProfile>(`?view=profile&id=${encodeURIComponent(id)}`);
}

export function submitAction(body: Record<string, unknown>) {
  return request<{ ok: boolean }>('', body);
}
