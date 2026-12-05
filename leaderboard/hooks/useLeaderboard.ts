'use client';

import { useEffect, useState } from 'react';
import { getLeaderboard } from '@/services/arcade';
import { errorMessage } from '@/lib/format';
import type { PublicData } from '@/lib/types';

const EMPTY_DATA: PublicData = { players: [], challenges: [], updatedAt: '' };
const REFRESH_INTERVAL = 5000;
const HIGHLIGHT_DURATION = 1800;

export function useLeaderboard() {
  const [data, setData] = useState(EMPTY_DATA);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [changedIds, setChangedIds] = useState<number[]>([]);
  const [lastSync, setLastSync] = useState('');

  useEffect(function startPolling() {
    let active = true;
    let busy = false;
    let previous: PublicData | null = null;
    let highlightTimer: ReturnType<typeof setTimeout> | undefined;

    function highlightChanges(next: PublicData) {
      if (!previous) return;

      const ids: number[] = [];
      for (const player of next.players) {
        const old = previous.players.find(p => p.id === player.id);
        if (old && (old.total !== player.total || old.rank !== player.rank)) {
          ids.push(player.id);
        }
      }

      if (ids.length > 0) {
        setChangedIds(ids);
        clearTimeout(highlightTimer);
        highlightTimer = setTimeout(clearHighlights, HIGHLIGHT_DURATION);
      }
    }

    function clearHighlights() {
      setChangedIds([]);
    }

    async function refresh() {
      if (busy) return;
      busy = true;
      try {
        const next = await getLeaderboard();
        if (!active) return;
        highlightChanges(next);
        previous = next;
        setData(next);
        setError('');
        setLastSync(new Date().toLocaleTimeString());
      } catch (error) {
        if (active) setError(errorMessage(error));
      } finally {
        busy = false;
        if (active) setLoading(false);
      }
    }

    void refresh();
    const timer = setInterval(refresh, REFRESH_INTERVAL);

    return function stopPolling() {
      active = false;
      clearInterval(timer);
      clearTimeout(highlightTimer);
    };
  }, []);

  return { data, loading, error, changedIds, lastSync };
}
