'use client';

import { useEffect, useState } from 'react';
import type { Ranking } from '@/lib/types';

export function useLeaderboard() {
  const [rankings, setRankings] = useState<Ranking[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [changedIds, setChangedIds] = useState<number[]>([]);
  const [lastSync, setLastSync] = useState('');

  useEffect(() => {
    const source = new EventSource('/api/v1/rankings/stream');
    let previous = new Map<number, Ranking>();
    let highlightTimer: ReturnType<typeof setTimeout>;

    source.onmessage = event => {
      const next: Ranking[] = JSON.parse(event.data).rankings;
      const changed = next.filter(row => {
        const old = previous.get(row.id);
        return old && (old.points !== row.points || old.rank !== row.rank || old.completed !== row.completed);
      });
      if (changed.length) {
        setChangedIds(changed.map(row => row.id));
        clearTimeout(highlightTimer);
        highlightTimer = setTimeout(() => setChangedIds([]), 1800);
      }
      previous = new Map(next.map(row => [row.id, row]));
      setRankings(next);
      setError('');
      setLoading(false);
      setLastSync(new Date().toLocaleTimeString());
    };

    source.onerror = () => {
      setLoading(false);
      setError('Connection interrupted. Reconnecting automatically.');
    };

    return () => {
      source.close();
      clearTimeout(highlightTimer);
    };
  }, []);

  return { rankings, loading, error, changedIds, lastSync };
}
