import { ArrowRight } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Stat } from '@/components/shared/Stat';
import { formatPoints } from '@/lib/format';
import type { AdminData, Result } from '@/lib/types';
import { ScoreTable } from './ScoreTable';
import type { Editor } from './types';

interface OverviewProps {
  data: AdminData;
  onOpen: (editor: Editor) => void;
  onViewScores: () => void;
}

export function AdminOverview({ data, onOpen, onViewScores }: OverviewProps) {
  const activePlayers = data.participants.filter(player => player.active);
  const activeChallenges = data.challenges.filter(challenge => challenge.active);
  const activeIds = new Set(activePlayers.map(player => player.id));
  let points = 0;
  for (const result of data.results) {
    if (activeIds.has(result.participant_id)) points += result.points;
  }

  function registerParticipant() { onOpen({ kind: 'participant' }); }
  function addChallenge() { onOpen({ kind: 'challenge' }); }
  function recordResult() { onOpen({ kind: 'score' }); }
  function correctResult(result: Result) { onOpen({ kind: 'score', item: result }); }

  return (
    <>
      <div className="stats admin-stats">
        <Stat label="Active participants" value={activePlayers.length} />
        <Stat label="Active challenges" value={activeChallenges.length} />
        <Stat label="Recorded results" value={data.results.length} />
        <Stat label="Points awarded" value={formatPoints(points)} />
      </div>
      <div className="quick-actions">
        <Button variant="outline" onClick={registerParticipant}><b>Register participant</b><span>Add a player to the arcade</span><ArrowRight size={16} strokeWidth={1.5} /></Button>
        <Button variant="outline" onClick={addChallenge}><b>Configure challenge</b><span>Set scoring rules for a game</span><ArrowRight size={16} strokeWidth={1.5} /></Button>
        <Button variant="outline" onClick={recordResult}><b>Record result</b><span>Award challenge points</span><ArrowRight size={16} strokeWidth={1.5} /></Button>
      </div>
      <div className="section-head">
        <h2>Recent results</h2>
        <Button variant="outline" className="btn btn-outline" onClick={onViewScores}>View all <ArrowRight size={16} strokeWidth={1.5} /></Button>
      </div>
      <ScoreTable results={data.results.slice(0, 6)} onEdit={correctResult} />
    </>
  );
}
