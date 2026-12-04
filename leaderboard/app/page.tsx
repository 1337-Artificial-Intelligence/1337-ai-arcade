export default function HomePage() {
  return (
    <main className="shell">
      <h1>1337 AI Arcade</h1>
      <p>Arcade leaderboard</p>
      <section>
        <h2>Rankings</h2>
        <table>
          <thead>
            <tr><th>Rank</th><th>Participant</th><th>Points</th></tr>
          </thead>
          <tbody>
            <tr><td colSpan={3}>No participants registered yet</td></tr>
          </tbody>
        </table>
      </section>
    </main>
  );
}
