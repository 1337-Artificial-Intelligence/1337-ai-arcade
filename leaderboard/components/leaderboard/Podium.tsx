import { Trophy } from 'lucide-react';
import { Card } from '@/components/ui/card';
import { PlayerAvatar } from '@/components/shared/PlayerAvatar';
import { formatPoints, formatRank } from '@/lib/format';
import type { Ranking } from '@/lib/types';

interface PodiumCardProps {
  department?: Ranking;
  place: number;
  updated?: boolean;
}

function PodiumCard({ department, place, updated }: PodiumCardProps) {
  const placeClass = `podium-card place-${place}`;

  if (!department) {
    return <Card className={`${placeClass} podium-empty`}>Awaiting department</Card>;
  }

  const updatedClass = updated ? 'score-updated' : '';
  let label = `Rank ${department.rank}`;
  if (department.rank === 1) label = place === 1 ? 'Leading score' : 'Joint leader';

  return (
    <Card className={`${placeClass} ${updatedClass}`}>
      <div className="podium-link">
        <div className="podium-top">
          <span className="place-label">
            {department.rank === 1 && <Trophy size={16} strokeWidth={1.5} />}
            {label}
          </span>
          <span className="podium-rank">{formatRank(department.rank)}</span>
        </div>
        <div className="podium-identity">
          <PlayerAvatar name={department.name} id={department.id} large />
          <h3>{department.name}</h3>
        </div>
        <div className="podium-points">{formatPoints(department.points)} <small>pts</small></div>
        <div className="podium-meta">
          <span>{department.completed} completed</span>
          <span>{department.won} won</span>
        </div>
        <div className="podium-base" aria-hidden="true" />
      </div>
    </Card>
  );
}

interface PodiumProps {
  departments: Ranking[];
  changedIds: number[];
  loading: boolean;
}

export function Podium({ departments, changedIds, loading }: PodiumProps) {
  const [first, second, third] = departments;

  return (
    <section className="section podium-section">
      <div className="section-head">
        <h2>Top departments</h2>
        <span className="caption">Highest total scores</span>
      </div>
      {departments.length === 0 ? (
        <Card className="empty-panel">{loading ? 'Loading rankings…' : 'No departments registered yet'}</Card>
      ) : (
        <div className="podium arcade-podium">
          <PodiumCard department={second} place={2} updated={!!second && changedIds.includes(second.id)} />
          <PodiumCard department={first} place={1} updated={!!first && changedIds.includes(first.id)} />
          <PodiumCard department={third} place={3} updated={!!third && changedIds.includes(third.id)} />
        </div>
      )}
    </section>
  );
}
