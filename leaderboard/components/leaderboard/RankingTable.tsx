import { Radio } from 'lucide-react';
import { Card } from '@/components/ui/card';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { PlayerAvatar } from '@/components/shared/PlayerAvatar';
import { formatPoints, formatRank } from '@/lib/format';
import type { Ranking } from '@/lib/types';

interface RankingRowProps {
  department: Ranking;
  maxPoints: number;
  updated: boolean;
}

function RankingRow({ department, maxPoints, updated }: RankingRowProps) {
  const rankClass = department.rank <= 3 ? department.rank : 0;
  const rowClass = updated ? 'score-updated' : '';
  const barClass = department.rank === 1 ? 'score-track leading-bar' : 'score-track';
  const score = Math.max(0, department.points);

  return (
    <TableRow className={rowClass}>
      <TableCell><span className={`rank rank-${rankClass}`}>{formatRank(department.rank)}</span></TableCell>
      <TableCell>
        <span className="player-cell">
          <PlayerAvatar id={department.id} name={department.name} />
          <strong>{department.name}</strong>
        </span>
      </TableCell>
      <TableCell className="numeric subtle">{department.completed}</TableCell>
      <TableCell className="numeric subtle">{department.won}</TableCell>
      <TableCell className="numeric">
        <div className="score-cell">
          <div>
            <strong className="points">{formatPoints(department.points)}</strong>
            <span className="point-unit"> pts</span>
          </div>
          <progress className={barClass} value={score} max={Math.max(1, maxPoints)} aria-hidden="true" />
        </div>
      </TableCell>
    </TableRow>
  );
}

interface RankingTableProps {
  departments: Ranking[];
  totalDepartments: number;
  maxPoints: number;
  changedIds: number[];
  emptyMessage: string;
}

export function RankingTable({ departments, totalDepartments, maxPoints, changedIds, emptyMessage }: RankingTableProps) {
  function renderDepartment(department: Ranking) {
    return <RankingRow key={department.id} department={department} maxPoints={maxPoints} updated={changedIds.includes(department.id)} />;
  }

  return (
    <Card className="table-wrap ranking-table">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Rank</TableHead>
            <TableHead>Department</TableHead>
            <TableHead className="numeric">Completed</TableHead>
            <TableHead className="numeric">Won</TableHead>
            <TableHead className="numeric score-column">Total points</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {departments.map(renderDepartment)}
          {departments.length === 0 && (
            <TableRow><TableCell colSpan={5} className="empty">{emptyMessage}</TableCell></TableRow>
          )}
        </TableBody>
      </Table>
      <div className="table-footer">
        <span>{departments.length} of {totalDepartments} departments</span>
        <span><Radio size={13} strokeWidth={1.5} /> Automatic updates</span>
      </div>
    </Card>
  );
}
