import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import type { AdminData, History } from '@/lib/types';
import { EmptyRow } from './EmptyRow';

export function HistoryTable({ data }: { data: AdminData }) {
  function renderEntry(entry: History) {
    const participant = data.participants.find(p => p.id === entry.participant_id);
    const challenge = data.challenges.find(c => c.id === entry.challenge_id);

    return (
      <TableRow key={entry.id}>
        <TableCell>{participant?.nickname} / {challenge?.name}</TableCell>
        <TableCell className="points">{entry.old_points ?? '—'} → {entry.new_points}</TableCell>
        <TableCell>{entry.admin}</TableCell>
        <TableCell>{entry.reason}</TableCell>
        <TableCell className="subtle">{entry.created_at}</TableCell>
      </TableRow>
    );
  }

  return (
    <div className="table-wrap">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Participant / challenge</TableHead>
            <TableHead>Points before → after</TableHead>
            <TableHead>Administrator</TableHead>
            <TableHead>Reason</TableHead>
            <TableHead>Date (UTC)</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {data.history.map(renderEntry)}
          {data.history.length === 0 && <EmptyRow columns={5} />}
        </TableBody>
      </Table>
    </div>
  );
}
