"use client";

import { Header } from '@/components/shared/Header';
import { Footer } from '@/components/shared/Footer';
import { useLeaderboard } from '@/hooks/useLeaderboard';
import { formatPoints } from '@/lib/format';
import type { Player } from '@/lib/types';

export default function LeaderboardPage() {
  const { data, loading, error } = useLeaderboard();

  function renderPlayer(player: Player) {
    return (
      <tr key={player.id}>
        <td>{player.rank}</td>
        <td>{player.nickname}</td>
        <td>{player.completed}</td>
        <td>{player.won}</td>
        <td>{formatPoints(player.total)}</td>
      </tr>
    );
  }

  let message = 'No participants registered yet';
  if (loading) message = 'Loading participants…';
  if (error) message = 'Unable to load rankings';

  return (
    <>
      <Header />
      <main className="shell">
        <h1>Arcade leaderboard</h1>
        <p>{data.players.length} participants · {data.challenges.length} active challenges</p>
        {error && <p className="error" role="alert">{error}</p>}
        <section className="section">
          <h2>Rankings</h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>Rank</th><th>Participant</th><th>Completed</th><th>Won</th><th>Points</th></tr>
              </thead>
              <tbody>
                {data.players.map(renderPlayer)}
                {data.players.length === 0 && <tr><td colSpan={5}>{message}</td></tr>}
              </tbody>
            </table>
          </div>
          <p className="muted">Refresh the page to see new results.</p>
        </section>
      </main>
      <Footer />
    </>
  );
}
