import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { formatPoints } from '@/lib/format';
import type { Result } from '@/lib/types';
import { EmptyRow } from './EmptyRow';

interface ScoreTableProps {
  results: Result[];
  onEdit: (result: Result) => void;
}

export function ScoreTable({ results, onEdit }: ScoreTableProps) {
  function renderResult(result: Result) {
    function handleEdit() {
      onEdit(result);
    }

    return (
      <TableRow key={result.id}>
        <TableCell><b>{result.participant_name}</b></TableCell>
        <TableCell>{result.challenge_name}</TableCell>
        <TableCell><Badge variant="outline" className={`status ${result.status}`}>{result.status}</Badge></TableCell>
        <TableCell className="numeric points">{formatPoints(result.points)}</TableCell>
        <TableCell>{result.admin}</TableCell>
        <TableCell><Button variant="ghost" className="text-btn" onClick={handleEdit}>Correct</Button></TableCell>
      </TableRow>
    );
  }

  return (
    <div className="table-wrap">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Participant</TableHead>
            <TableHead>Challenge</TableHead>
            <TableHead>Result</TableHead>
            <TableHead className="numeric">Points</TableHead>
            <TableHead>Recorded by</TableHead>
            <TableHead>Actions</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {results.map(renderResult)}
          {results.length === 0 && <EmptyRow columns={6} />}
        </TableBody>
      </Table>
    </div>
  );
}
