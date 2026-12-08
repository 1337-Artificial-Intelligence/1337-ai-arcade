import { Card } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { PlayerAvatar } from '@/components/shared/PlayerAvatar';
import { Stat } from '@/components/shared/Stat';
import { formatPoints } from '@/lib/format';
import type { PlayerProfile } from '@/lib/types';

export function ProfileDetails({ data }: { data: PlayerProfile }) {
  const { player, results } = data;

  function renderResult(result: PlayerProfile['results'][number]) {
    return (
      <TableRow key={result.id}>
        <TableCell><strong>{result.challenge_name}</strong></TableCell>
        <TableCell><Badge variant="outline" className={`status ${result.status}`}>{result.status}</Badge></TableCell>
        <TableCell className="numeric points">{formatPoints(result.points)}</TableCell>
        <TableCell className="subtle">{result.updated_at.slice(0, 10)}</TableCell>
      </TableRow>
    );
  }

  return (
    <>
      <Card className="profile-hero">
        <PlayerAvatar id={player.id} name={player.nickname} large />
        <div>
          <span className="kicker">Player profile · #{player.rank}</span>
          <h1>{player.nickname}</h1>
          <p>Arcade participant</p>
        </div>
        <div className="profile-score">
          <span>Total points</span>
          <strong>{formatPoints(player.total)}</strong>
        </div>
      </Card>
      <div className="stats">
        <Stat label="Overall rank" value={`#${player.rank}`} />
        <Stat label="Completed" value={player.completed} />
        <Stat label="Won" value={player.won} />
        <Stat label="Played" value={player.played} />
      </div>
      <section className="section">
        <div className="section-head"><h2>Challenge results</h2></div>
        <div className="table-wrap">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Challenge</TableHead>
                <TableHead>Result</TableHead>
                <TableHead className="numeric">Points</TableHead>
                <TableHead>Date</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {results.map(renderResult)}
              {results.length === 0 && (
                <TableRow><TableCell colSpan={4} className="empty">No results recorded yet</TableCell></TableRow>
              )}
            </TableBody>
          </Table>
        </div>
      </section>
    </>
  );
}
