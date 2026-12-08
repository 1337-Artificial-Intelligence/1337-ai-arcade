import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { formatPoints } from '@/lib/format';
import type { Challenge } from '@/lib/types';
import { EmptyRow } from './EmptyRow';

interface ChallengeTableProps {
  challenges: Challenge[];
  onEdit: (challenge: Challenge) => void;
}

export function ChallengeTable({ challenges, onEdit }: ChallengeTableProps) {
  function renderChallenge(challenge: Challenge) {
    const statusClass = challenge.active ? 'status won' : 'status lost';
    const statusLabel = challenge.active ? 'Enabled' : 'Disabled';

    function handleEdit() {
      onEdit(challenge);
    }

    return (
      <TableRow key={challenge.id}>
        <TableCell><b>{challenge.name}</b><small className="block muted">{challenge.description}</small></TableCell>
        <TableCell className="numeric">{formatPoints(challenge.completed_points)}</TableCell>
        <TableCell className="numeric">{formatPoints(challenge.won_points)}</TableCell>
        <TableCell className="numeric">{formatPoints(challenge.lost_points)}</TableCell>
        <TableCell><Badge variant="outline" className={statusClass}>{statusLabel}</Badge></TableCell>
        <TableCell><Button variant="ghost" className="text-btn" onClick={handleEdit}>Edit</Button></TableCell>
      </TableRow>
    );
  }

  return (
    <div className="table-wrap">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Challenge</TableHead>
            <TableHead className="numeric">Completed</TableHead>
            <TableHead className="numeric">Won</TableHead>
            <TableHead className="numeric">Lost</TableHead>
            <TableHead>Status</TableHead><TableHead>Actions</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {challenges.map(renderChallenge)}
          {challenges.length === 0 && <EmptyRow columns={6} />}
        </TableBody>
      </Table>
    </div>
  );
}
