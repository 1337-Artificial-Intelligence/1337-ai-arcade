export function formatPoints(points: number) {
  return points.toLocaleString('en-US');
}

export function formatRank(rank: number) {
  return String(rank).padStart(2, '0');
}

export function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : 'Unexpected error';
}
