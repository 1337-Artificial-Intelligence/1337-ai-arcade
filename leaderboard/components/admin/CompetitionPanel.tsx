import { useEffect, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Input } from '@/components/ui/input';
import { Dialog, DialogContent, DialogTitle } from '@/components/ui/dialog';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { errorMessage, formatPoints } from '@/lib/format';
import type { Competition } from '@/lib/types';
import { getCompetitionHistory } from '@/services/arcade';
import { EmptyRow } from './EmptyRow';
import type { CompetitionTab, Editor, SaveAction } from './types';

interface Props {
  tab: CompetitionTab;
  data: Competition;
  open: (editor: Editor) => void;
  save: SaveAction;
  busy: boolean;
}

function Status({ active }: { active: number }) {
  return <Badge variant="outline" className={active ? 'status won' : 'status lost'}>{active ? 'Enabled' : 'Disabled'}</Badge>;
}

export function CompetitionPanel({ tab, data, open, save, busy }: Props) {
  if (tab === 'sessions' || tab === 'adjustments') {
    return <CompetitionHistory key={tab} view={tab} />;
  }

  if (tab === 'games') {
    return (
      <>
        <div className="competition-actions">
          <Button className="btn btn-primary" onClick={() => open({ kind: 'game' })}>Register game</Button>
        </div>
        <div className="table-wrap">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>ID</TableHead><TableHead>Game</TableHead><TableHead>Status</TableHead>
                <TableHead>Completion points</TableHead><TableHead>Victory points</TableHead><TableHead>Actions</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {data.games.map(game => (
                <TableRow key={game.id}>
                  <TableCell>{game.id}</TableCell>
                  <TableCell><b>{game.name}</b></TableCell>
                  <TableCell><Status active={game.active} /></TableCell>
                  <TableCell>{formatPoints(game.completedPoints)}</TableCell>
                  <TableCell>{formatPoints(game.wonPoints)}</TableCell>
                  <TableCell>
                    <div className="inline-actions">
                      <Button variant="ghost" className="text-btn" onClick={() => open({ kind: 'game', item: game })}>Edit</Button>
                      <Button variant="ghost" className="text-btn" disabled={busy} onClick={() => {
                        if (window.confirm(`Rotate the key for ${game.name}? The current key will stop working immediately.`)) {
                          void save({ action: 'game.rotate', id: game.id }, 'Game key rotated.');
                        }
                      }}>Rotate key</Button>
                    </div>
                  </TableCell>
                </TableRow>
              ))}
              {!data.games.length && <EmptyRow columns={6} />}
            </TableBody>
          </Table>
        </div>
      </>
    );
  }

  const standings = new Map(data.rankings.map(row => [row.id, row]));
  return (
    <>
      <div className="competition-actions">
        <Button className="btn btn-primary" onClick={() => open({ kind: 'department' })}>Add department</Button>
        <Button variant="outline" className="btn btn-outline danger" onClick={() => open({ kind: 'reset' })}>Reset competition</Button>
      </div>
      <div className="table-wrap">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Department</TableHead><TableHead>Status</TableHead><TableHead>Points</TableHead>
              <TableHead>Completed</TableHead><TableHead>Won</TableHead><TableHead>Actions</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {data.departments.map(department => {
              const row = standings.get(department.id);
              return (
                <TableRow key={department.id}>
                  <TableCell><b>{department.name}</b></TableCell>
                  <TableCell><Status active={department.active} /></TableCell>
                  <TableCell>{row ? formatPoints(row.points) : '—'}</TableCell>
                  <TableCell>{row?.completed ?? '—'}</TableCell>
                  <TableCell>{row?.won ?? '—'}</TableCell>
                  <TableCell>
                    <div className="inline-actions">
                      <Button variant="ghost" className="text-btn" onClick={() => open({ kind: 'department', item: department })}>Edit</Button>
                      <Button variant="ghost" className="text-btn" onClick={() => open({ kind: 'adjustment', item: department })}>Adjust points</Button>
                    </div>
                  </TableCell>
                </TableRow>
              );
            })}
            {!data.departments.length && <EmptyRow columns={6} />}
          </TableBody>
        </Table>
      </div>
    </>
  );
}

function CompetitionHistory({ view }: { view: 'sessions' | 'adjustments' }) {
  const [page, setPage] = useState(0);
  const [revision, setRevision] = useState(0);
  const [history, setHistory] = useState<Awaited<ReturnType<typeof getCompetitionHistory>>>();
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    setError('');
    setHistory(undefined);
    getCompetitionHistory(view, page).then(result => {
      if (active) setHistory(result);
    }).catch(error => {
      if (active) setError(errorMessage(error));
    });
    return () => { active = false; };
  }, [view, page, revision]);

  const headers = view === 'sessions'
    ? ['Started', 'Game', 'Department', 'Outcome', 'Points', 'Ended', 'Period', 'Session ID']
    : ['Date', 'Department', 'Points', 'Reason', 'Admin', 'Period'];

  return (
    <>
      <div className="competition-actions">
        <Button variant="outline" onClick={() => setRevision(revision + 1)}>Refresh</Button>
        <Button variant="outline" disabled={!page} onClick={() => setPage(page - 1)}>Previous</Button>
        <span>Page {page + 1}</span>
        <Button variant="outline" disabled={!history?.more} onClick={() => setPage(page + 1)}>Next</Button>
      </div>
      {error && <p role="alert" className="error">{error}</p>}
      {!history && !error && <p>Loading history…</p>}
      {history && (
        <div className="table-wrap">
          <Table>
            <TableHeader><TableRow>{headers.map(header => <TableHead key={header}>{header}</TableHead>)}</TableRow></TableHeader>
            <TableBody>
              {history.rows.map(row => 'outcome' in row ? (
                <TableRow key={row.id}>
                  <TableCell>{new Date(row.startedAt).toLocaleString()}</TableCell>
                  <TableCell>{row.game}</TableCell><TableCell>{row.department}</TableCell>
                  <TableCell>{row.outcome}</TableCell><TableCell>{row.points ?? '—'}</TableCell>
                  <TableCell>{row.endedAt === null ? '—' : new Date(row.endedAt).toLocaleString()}</TableCell>
                  <TableCell>{row.period}</TableCell><TableCell>{row.id}</TableCell>
                </TableRow>
              ) : (
                <TableRow key={`${row.department === null ? 'reset' : 'adjustment'}-${row.id}`}>
                  <TableCell>{new Date(row.createdAt).toLocaleString()}</TableCell>
                  <TableCell>{row.department ?? 'All departments'}</TableCell>
                  <TableCell>{row.points === null ? '—' : row.points > 0 ? `+${row.points}` : row.points}</TableCell>
                  <TableCell className="adjustment-reason">{row.reason}</TableCell>
                  <TableCell>{row.admin}</TableCell><TableCell>{row.period}</TableCell>
                </TableRow>
              ))}
              {!history.rows.length && <EmptyRow columns={headers.length} />}
            </TableBody>
          </Table>
        </div>
      )}
    </>
  );
}

export function GameKeyDialog({ gameId, apiKey, onClose }: { apiKey: string; gameId: number; onClose: () => void }) {
  return (
    <Dialog open onOpenChange={onClose}>
      <DialogContent className="modal" aria-describedby={undefined}>
        <DialogTitle>Game {gameId} API key</DialogTitle>
        <p>Copy this key into the game server’s secret storage. It appears only once. Keep it out of browser code.</p>
        <Input aria-label="Game API key" readOnly value={apiKey} autoFocus onFocus={event => event.target.select()} />
        <Button className="btn btn-primary" onClick={onClose}>Done</Button>
      </DialogContent>
    </Dialog>
  );
}
