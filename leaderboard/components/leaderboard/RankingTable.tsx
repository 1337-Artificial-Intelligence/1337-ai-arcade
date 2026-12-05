import Link from 'next/link';
import { ArrowRight, RefreshCw } from 'lucide-react';
import { Card } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { PlayerAvatar } from '@/components/shared/PlayerAvatar';
import { formatPoints, formatRank } from '@/lib/format';
import type { Player } from '@/lib/types';

interface RankingRowProps {
  player: Player;
  maxPoints: number;
  updated: boolean;
}

function RankingRow({ player, maxPoints, updated }: RankingRowProps) {
  const rankClass = player.rank <= 3 ? player.rank : 0;
  const rowClass = updated ? 'score-updated' : '';
  const barClass = player.rank === 1 ? 'score-track leading-bar' : 'score-track';
  const score = Math.max(0, player.total);

  return (
    <TableRow className={rowClass}>
      <TableCell><span className={`rank rank-${rankClass}`}>{formatRank(player.rank)}</span></TableCell>
      <TableCell>
        <Link className="player-cell" href={`/player/${player.id}`}>
          <PlayerAvatar id={player.id} name={player.nickname} />
          <strong>{player.nickname}</strong>
        </Link>
      </TableCell>
      <TableCell className="numeric subtle">{player.completed}</TableCell>
      <TableCell className="numeric subtle">{player.won}</TableCell>
      <TableCell className="numeric">
        <div className="score-cell">
          <div>
            <strong className="points">{formatPoints(player.total)}</strong>
            <span className="point-unit"> pts</span>
          </div>
          <progress className={barClass} value={score} max={Math.max(1, maxPoints)} aria-hidden="true" />
        </div>
      </TableCell>
      <TableCell>
        <Button asChild size="icon" variant="ghost">
          <Link aria-label={`View ${player.nickname}'s profile`} href={`/player/${player.id}`}>
            <ArrowRight size={16} strokeWidth={1.5} />
          </Link>
        </Button>
      </TableCell>
    </TableRow>
  );
}

interface RankingTableProps {
  players: Player[];
  totalPlayers: number;
  maxPoints: number;
  changedIds: number[];
  emptyMessage: string;
}

export function RankingTable({ players, totalPlayers, maxPoints, changedIds, emptyMessage }: RankingTableProps) {
  function renderPlayer(player: Player) {
    return <RankingRow key={player.id} player={player} maxPoints={maxPoints} updated={changedIds.includes(player.id)} />;
  }

  return (
    <Card className="table-wrap ranking-table">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Rank</TableHead>
            <TableHead>Player</TableHead>
            <TableHead className="numeric">Completed</TableHead>
            <TableHead className="numeric">Won</TableHead>
            <TableHead className="numeric score-column">Total points</TableHead>
            <TableHead><span className="sr-only">Profile</span></TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {players.map(renderPlayer)}
          {players.length === 0 && (
            <TableRow><TableCell colSpan={6} className="empty">{emptyMessage}</TableCell></TableRow>
          )}
        </TableBody>
      </Table>
      <div className="table-footer">
        <span>{players.length} of {totalPlayers} players</span>
        <span><RefreshCw size={13} strokeWidth={1.5} /> Refresh page for latest scores</span>
      </div>
    </Card>
  );
}
