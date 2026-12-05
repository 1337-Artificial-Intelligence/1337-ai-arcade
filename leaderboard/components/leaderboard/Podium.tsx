import Link from 'next/link';
import { ArrowRight, Trophy } from 'lucide-react';
import { Card } from '@/components/ui/card';
import { PlayerAvatar } from '@/components/shared/PlayerAvatar';
import { formatPoints, formatRank } from '@/lib/format';
import type { Player } from '@/lib/types';

interface PodiumCardProps {
  player?: Player;
  place: number;
  updated?: boolean;
}

function PodiumCard({ player, place, updated }: PodiumCardProps) {
  const placeClass = `podium-card place-${place}`;

  if (!player) {
    return <Card className={`${placeClass} podium-empty`}>Awaiting player</Card>;
  }

  const updatedClass = updated ? 'score-updated' : '';
  let label = `Rank ${player.rank}`;
  if (player.rank === 1) label = place === 1 ? 'Leading score' : 'Joint leader';

  return (
    <Card className={`${placeClass} ${updatedClass}`}>
      <Link href={`/player/${player.id}`} className="podium-link">
        <div className="podium-top">
          <span className="place-label">
            {player.rank === 1 && <Trophy size={16} strokeWidth={1.5} />}
            {label}
          </span>
          <span className="podium-rank">{formatRank(player.rank)}</span>
        </div>
        <div className="podium-identity">
          <PlayerAvatar name={player.nickname} id={player.id} large />
          <h3>{player.nickname}</h3>
        </div>
        <div className="podium-points">{formatPoints(player.total)} <small>pts</small></div>
        <div className="podium-meta">
          <span>{player.completed} completed</span>
          <span>{player.won} won</span>
          <ArrowRight size={16} strokeWidth={1.5} />
        </div>
        <div className="podium-base" aria-hidden="true" />
      </Link>
    </Card>
  );
}

interface PodiumProps {
  players: Player[];
  changedIds: number[];
  loading: boolean;
}

export function Podium({ players, changedIds, loading }: PodiumProps) {
  const [first, second, third] = players;

  return (
    <section className="section podium-section">
      <div className="section-head">
        <h2>Top players</h2>
        <span className="caption">Highest total scores</span>
      </div>
      {players.length === 0 ? (
        <Card className="empty-panel">{loading ? 'Loading rankings…' : 'No scores recorded yet'}</Card>
      ) : (
        <div className="podium arcade-podium">
          <PodiumCard player={second} place={2} updated={!!second && changedIds.includes(second.id)} />
          <PodiumCard player={first} place={1} updated={!!first && changedIds.includes(first.id)} />
          <PodiumCard player={third} place={3} updated={!!third && changedIds.includes(third.id)} />
        </div>
      )}
    </section>
  );
}
