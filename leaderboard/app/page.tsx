'use client';

import { useState, type ChangeEvent } from 'react';
import { Maximize, Search } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Input } from '@/components/ui/input';
import { Header } from '@/components/shared/Header';
import { Footer } from '@/components/shared/Footer';
import { LeaderboardStats } from '@/components/leaderboard/LeaderboardStats';
import { Podium } from '@/components/leaderboard/Podium';
import { RankingTable } from '@/components/leaderboard/RankingTable';
import { useLeaderboard } from '@/hooks/useLeaderboard';
import { useFullscreen } from '@/hooks/useFullscreen';

export default function LeaderboardPage() {
  const { data, loading, error, changedIds, lastSync } = useLeaderboard();
  const { fullscreen, toggleFullscreen } = useFullscreen();
  const [query, setQuery] = useState('');

  const players = data.players.filter(player =>
    player.nickname.toLowerCase().includes(query.toLowerCase())
  );
  const maxPoints = Math.max(0, ...data.players.map(player => player.total));
  const displayClass = fullscreen ? 'display-mode' : '';
  const fullscreenLabel = fullscreen ? 'Exit display' : 'Fullscreen';
  const syncLabel = lastSync ? `Synced at ${lastSync}` : 'Refreshes every 5s';
  let liveLabel = 'Live scoreboard';
  if (loading) liveLabel = 'Connecting';
  if (error) liveLabel = 'Offline';

  let emptyMessage = 'No participants registered yet';
  if (query) emptyMessage = 'No matching players';
  if (loading) emptyMessage = 'Loading players…';

  function handleSearch(event: ChangeEvent<HTMLInputElement>) {
    setQuery(event.target.value);
  }

  async function handleFullscreen() {
    if (!fullscreen) setQuery('');
    await toggleFullscreen();
  }

  const fullscreenButton = (
    <Button variant="outline" size="sm" className="compact" onClick={handleFullscreen}>
      <Maximize size={16} strokeWidth={1.5} />
      <span>{fullscreenLabel}</span>
    </Button>
  );

  return (
    <div className={displayClass}>
      <Header action={fullscreenButton} />
      <main className="shell public-shell arcade-shell">
        <section className="hero">
          <div className="hero-copy">
            <div className="eyebrow">1337 AI Arcade / Club Fair</div>
            <h1>Arcade leaderboard<span className="heading-dot">.</span></h1>
            <p>See who is leading across games and AI challenges</p>
          </div>
          <div className="hero-index">
            <Badge variant="outline" className="live">
              <i className={error ? 'offline' : ''} />
              {liveLabel}
            </Badge>
            <span className="sync-label">{syncLabel}</span>
          </div>
        </section>

        <LeaderboardStats data={data} />
        <Podium players={data.players} changedIds={changedIds} loading={loading} />

        <section className="section rankings">
          <div className="section-head">
            <h2>Overall leaderboard <span className="heading-count">{data.players.length}</span></h2>
            <div className="ranking-tools">
              <label className="search">
                <Search size={16} strokeWidth={1.5} />
                <Input aria-label="Search players" placeholder="Search players" value={query} onChange={handleSearch} />
              </label>
            </div>
          </div>
          {error && <p role="alert" className="error">{error} — retrying automatically</p>}
          <RankingTable players={players} totalPlayers={data.players.length} maxPoints={maxPoints} changedIds={changedIds} emptyMessage={emptyMessage} />
        </section>
      </main>
      <Footer />
    </div>
  );
}
