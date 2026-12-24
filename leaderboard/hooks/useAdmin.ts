'use client';

import { useEffect, useState } from 'react';
import { ApiError, getAdminData, submitAction } from '@/services/arcade';
import { errorMessage } from '@/lib/format';
import type { AdminData } from '@/lib/types';
import type { Editor } from '@/components/admin/types';

export function useAdmin() {
  const [data, setData] = useState<AdminData | null>(null);
  const [ready, setReady] = useState(false);
  const [editor, setEditor] = useState<Editor | null>(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [credential, setCredential] = useState<{ key: string; gameId: number } | null>(null);
  const [busy, setBusy] = useState(false);

  async function load() {
    try {
      const next = await getAdminData();
      setData(next);
      setError('');
    } catch (error) {
      setData(null);
      if (!(error instanceof ApiError && error.status === 401)) {
        setError(errorMessage(error));
      }
    } finally {
      setReady(true);
    }
  }

  useEffect(function loadOnMount() {
    void load();
  }, []);

  function openEditor(next: Editor) {
    setEditor(next);
    setError('');
    setNotice('');
  }

  function closeEditor() {
    setEditor(null);
    setError('');
  }

  function clearNotice() {
    setNotice('');
  }

  async function save(body: Record<string, unknown>, message: string) {
    setBusy(true);
    setError('');
    setNotice('');
    try {
      const result = await submitAction(body);
      if (result.key && result.gameId) setCredential({ key: result.key, gameId: result.gameId });
      setEditor(null);
      setNotice(message);
      await load();
    } catch (error) {
      setError(errorMessage(error));
      if (error instanceof ApiError && error.status === 401 && body.action !== 'login') {
        setData(null);
        setEditor(null);
      }
    } finally {
      setBusy(false);
    }
  }

  return { data, credential, clearCredential: () => setCredential(null), ready, editor, error, notice, busy, save, openEditor, closeEditor, clearNotice };
}
