"use client";

import { Header } from '@/components/shared/Header';
import { Footer } from '@/components/shared/Footer';
import { LeaderboardStats } from '@/components/leaderboard/LeaderboardStats';
import { Podium } from '@/components/leaderboard/Podium';
import { RankingTable } from '@/components/leaderboard/RankingTable';
import { useLeaderboard } from '@/hooks/useLeaderboard';

export default function LeaderboardPage() {
  const { data, loading, error } = useLeaderboard();
  const maxPoints = Math.max(0, ...data.players.map(player => player.total));
  const emptyMessage = loading ? 'Loading players…' : 'No participants registered yet';

  return (
    <>
      <Header />
      <main className="shell public-shell arcade-shell">
        <section className="hero">
          <div className="hero-copy">
            <div className="eyebrow">1337 AI Arcade / Club Fair</div>
            <h1>Arcade leaderboard<span className="heading-dot">.</span></h1>
            <p>See who is leading across games and AI challenges</p>
          </div>
        </section>
        <LeaderboardStats data={data} />
        <Podium players={data.players} changedIds={[]} loading={loading} />
        <section className="section rankings">
          <div className="section-head">
            <h2>Overall leaderboard <span className="heading-count">{data.players.length}</span></h2>
          </div>
          {error && <p role="alert" className="error">{error}</p>}
          <RankingTable players={data.players} totalPlayers={data.players.length} maxPoints={maxPoints} changedIds={[]} emptyMessage={emptyMessage} />
        </section>
      </main>
      <Footer />
    </>
  );
}
