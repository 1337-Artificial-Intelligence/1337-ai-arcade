import { Stat } from '@/components/shared/Stat';
import { formatPoints } from '@/lib/format';
import type { PublicData } from '@/lib/types';

export function LeaderboardStats({ data }: { data: PublicData }) {
  let points = 0;
  let wins = 0;

  for (const player of data.players) {
    points += player.total;
    wins += player.won;
  }

  return (
    <div className="stats arcade-stats">
      <Stat label="Participants" value={formatPoints(data.players.length)} />
      <Stat label="Active challenges" value={formatPoints(data.challenges.length)} />
      <Stat label="Points awarded" value={formatPoints(points)} />
      <Stat label="Challenges won" value={formatPoints(wins)} />
    </div>
  );
}
