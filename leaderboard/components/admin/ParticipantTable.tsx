import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { PlayerAvatar } from '@/components/shared/PlayerAvatar';
import type { Participant, Result } from '@/lib/types';
import { EmptyRow } from './EmptyRow';

interface ParticipantTableProps {
  participants: Participant[];
  results: Result[];
  onEdit: (participant: Participant) => void;
  onArchive: (participant: Participant) => void;
}

export function ParticipantTable({ participants, results, onEdit, onArchive }: ParticipantTableProps) {
  function renderParticipant(participant: Participant) {
    const count = results.filter(result => result.participant_id === participant.id).length;
    const statusClass = participant.active ? 'status won' : 'status lost';
    const statusLabel = participant.active ? 'Active' : 'Archived';

    function handleEdit() {
      onEdit(participant);
    }

    function handleArchive() {
      onArchive(participant);
    }

    return (
      <TableRow key={participant.id}>
        <TableCell>
          <span className="player-cell"><PlayerAvatar name={participant.nickname} id={participant.id} /><b>{participant.name}</b></span>
        </TableCell>
        <TableCell>{participant.nickname}</TableCell>
        <TableCell><Badge variant="outline" className={statusClass}>{statusLabel}</Badge></TableCell>
        <TableCell>{count}</TableCell>
        <TableCell>
          <div className="inline-actions">
            <Button variant="ghost" className="text-btn" onClick={handleEdit}>Edit</Button>
            {participant.active === 1 && <Button variant="ghost" className="text-btn danger" onClick={handleArchive}>Archive</Button>}
          </div>
        </TableCell>
      </TableRow>
    );
  }

  return (
    <div className="table-wrap">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Participant</TableHead><TableHead>Nickname</TableHead><TableHead>Status</TableHead><TableHead>Results</TableHead><TableHead>Actions</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {participants.map(renderParticipant)}
          {participants.length === 0 && <EmptyRow columns={5} />}
        </TableBody>
      </Table>
    </div>
  );
}
