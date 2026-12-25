'use client';

import { useState } from 'react';
import { LogOut, Plus } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Header } from '@/components/shared/Header';
import { AdminLogin } from '@/components/admin/AdminLogin';
import { AdminSidebar, adminPages } from '@/components/admin/AdminSidebar';
import { CompetitionPanel, GameKeyDialog } from '@/components/admin/CompetitionPanel';
import { AdminOverview } from '@/components/admin/AdminOverview';
import { AdminEditor } from '@/components/admin/AdminEditor';
import { ParticipantTable } from '@/components/admin/ParticipantTable';
import { ChallengeTable } from '@/components/admin/ChallengeTable';
import { ScoreTable } from '@/components/admin/ScoreTable';
import { HistoryTable } from '@/components/admin/HistoryTable';
import { RecordFilters } from '@/components/admin/RecordFilters';
import { useAdmin } from '@/hooks/useAdmin';
import type { AdminTab } from '@/components/admin/types';
import type { Participant, Challenge, Result } from '@/lib/types';

export default function AdminPage() {
  const admin = useAdmin();
  const [tab, setTab] = useState<AdminTab>('departments');
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState('all');

  function switchTab(next: AdminTab) {
    setTab(next);
    setQuery('');
    setFilter('all');
    admin.clearNotice();
  }

  function showScores() { switchTab('scores'); }

  function logout() {
    void admin.save({ action: 'logout' }, 'Signed out.');
  }

  function editParticipant(participant: Participant) {
    admin.openEditor({ kind: 'participant', item: participant });
  }

  function editChallenge(challenge: Challenge) {
    admin.openEditor({ kind: 'challenge', item: challenge });
  }

  function editScore(result: Result) {
    admin.openEditor({ kind: 'score', item: result });
  }

  function archiveParticipant(participant: Participant) {
    const confirmed = window.confirm(`Archive ${participant.nickname}? Their scores will be hidden from the public leaderboard.`);
    if (confirmed) void admin.save({ action: 'participant.archive', id: participant.id }, 'Participant archived.');
  }

  function openNewRecord() {
    if (tab === 'participants') admin.openEditor({ kind: 'participant' });
    else if (tab === 'challenges') admin.openEditor({ kind: 'challenge' });
    else admin.openEditor({ kind: 'score' });
  }

  function matches(text: string) {
    return text.toLowerCase().includes(query.toLowerCase());
  }

  function matchesActive(active: number) {
    if (filter === 'all') return true;
    return filter === 'active' ? Boolean(active) : !active;
  }

  if (!admin.ready) {
    return <><Header admin /><main className="shell"><div className="empty-panel">Loading administration…</div></main></>;
  }

  if (!admin.data) {
    return <AdminLogin busy={admin.busy} error={admin.error} save={admin.save} />;
  }

  const data = admin.data;
  const page = adminPages.find(item => item.id === tab);
  const participants = data.participants.filter(p => matches(`${p.name} ${p.nickname}`) && matchesActive(p.active));
  const challenges = data.challenges.filter(c => matches(c.name) && matchesActive(c.active));
  const results = data.results.filter(r => matches(`${r.participant_name} ${r.challenge_name}`) && (filter === 'all' || r.status === filter));
  const showFilters = tab === 'participants' || tab === 'challenges' || tab === 'scores';

  let actionLabel = 'Record result';
  if (tab === 'participants') actionLabel = 'Add participant';
  if (tab === 'challenges') actionLabel = 'Add challenge';

  const logoutButton = (
    <Button variant="outline" className="btn btn-outline compact" onClick={logout} disabled={admin.busy}>
      <LogOut size={16} strokeWidth={1.5} /> Sign out
    </Button>
  );

  return (
    <>
      <Header admin action={logoutButton} />
      <div className="admin-layout">
        <AdminSidebar admin={data.admin} tab={tab} onTabChange={switchTab} />
        <main className="admin-main">
          <div className="admin-heading">
            <div>
              <div className="eyebrow">Arcade administration</div>
              <h1>{page?.label}</h1>
              <p>{page?.description}</p>
            </div>
            {showFilters && <Button className="btn btn-primary" onClick={openNewRecord}><Plus size={16} strokeWidth={1.5} /> {actionLabel}</Button>}
          </div>
          {admin.notice && <p role="status" className="notice">{admin.notice}</p>}
          {admin.error && !admin.editor && <p role="alert" className="error">{admin.error}</p>}
          {showFilters && <RecordFilters query={query} filter={filter} scores={tab === 'scores'} onQueryChange={setQuery} onFilterChange={setFilter} />}
          {(tab === 'departments' || tab === 'games' || tab === 'sessions' || tab === 'adjustments') && (
            <CompetitionPanel tab={tab} data={data.competition} open={admin.openEditor} save={admin.save} busy={admin.busy} />
          )}
          {tab === 'overview' && <AdminOverview data={data} onOpen={admin.openEditor} onViewScores={showScores} />}
          {tab === 'participants' && <ParticipantTable participants={participants} results={data.results} onEdit={editParticipant} onArchive={archiveParticipant} />}
          {tab === 'challenges' && <ChallengeTable challenges={challenges} onEdit={editChallenge} />}
          {tab === 'scores' && <ScoreTable results={results} onEdit={editScore} />}
          {tab === 'history' && <HistoryTable data={data} />}
        </main>
      </div>
      {admin.credential && <GameKeyDialog gameId={admin.credential.gameId} apiKey={admin.credential.key} onClose={admin.clearCredential} />}
      {admin.editor && <AdminEditor key={`${admin.editor.kind}-${admin.editor.item?.id ?? 'new'}`} editor={admin.editor} data={data} busy={admin.busy} error={admin.error} onClose={admin.closeEditor} save={admin.save} />}
    </>
  );
}
