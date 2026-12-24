import { Stat } from '@/components/shared/Stat';
import { formatPoints } from '@/lib/format';
import type { Ranking } from '@/lib/types';

export function LeaderboardStats({ rankings }: { rankings: Ranking[] }) {
  let points = 0;
  let completed = 0;
  let wins = 0;

  for (const department of rankings) {
    points += department.points;
    completed += department.completed;
    wins += department.won;
  }

  return (
    <div className="stats arcade-stats">
      <Stat label="Departments" value={formatPoints(rankings.length)} />
      <Stat label="Challenges completed" value={formatPoints(completed)} />
      <Stat label="Total points" value={formatPoints(points)} />
      <Stat label="Challenges won" value={formatPoints(wins)} />
    </div>
  );
}
