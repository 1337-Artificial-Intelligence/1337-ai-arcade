import { useState, type FormEvent, type ChangeEvent } from 'react';
import { Input } from '@/components/ui/input';
import type { AdminData, Result, Participant, Challenge, Status } from '@/lib/types';
import { FormDialog } from './FormDialog';
import type { CommonFormProps } from './types';

interface ScoreFormProps extends CommonFormProps {
  data: AdminData;
  result?: Result;
}

export function ScoreForm({ data, result, busy, error, onClose, save }: ScoreFormProps) {
  const firstChallenge = data.challenges.find(challenge => challenge.active);
  const [challengeId, setChallengeId] = useState(result?.challenge_id ?? firstChallenge?.id ?? 0);
  const [status, setStatus] = useState<Status>(result?.status ?? 'completed');
  const challenge = data.challenges.find(item => item.id === challengeId);
  const participants = data.participants.filter(item => item.active || item.id === result?.participant_id);
  const challenges = data.challenges.filter(item => item.active || item.id === result?.challenge_id);
  const points = challenge?.[`${status}_points`] ?? 0;
  const title = result ? 'Correct result' : 'Record result';

  function handleChallengeChange(event: ChangeEvent<HTMLSelectElement>) {
    setChallengeId(Number(event.target.value));
  }

  function handleStatusChange(event: ChangeEvent<HTMLSelectElement>) {
    setStatus(event.target.value as Status);
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);

    if (result) {
      const correction = {
        action: 'result.correct',
        participant_id: result.participant_id,
        challenge_id: challengeId,
        status,
        points: Number(form.get('points')),
        reason: form.get('reason'),
        revision: result.revision,
      };
      void save(correction, 'Result corrected.');
      return;
    }

    const newResult = {
      action: 'result.record',
      participant_id: Number(form.get('participant')),
      challenge_id: challengeId,
      status,
    };
    void save(newResult, 'Result recorded.');
  }

  function renderParticipant(item: Participant) {
    return <option key={item.id} value={item.id}>{item.nickname}</option>;
  }

  function renderChallenge(item: Challenge) {
    return <option key={item.id} value={item.id}>{item.name}</option>;
  }

  return (
    <FormDialog title={title} submitLabel="Save result" busy={busy} error={error} disabled={!challengeId} onClose={onClose} onSubmit={handleSubmit}>
      <label>
        Participant
        <select name="participant" defaultValue={result?.participant_id ?? ''} required disabled={Boolean(result)}>
          <option value="" disabled>Select participant</option>
          {participants.map(renderParticipant)}
        </select>
      </label>
      <label>
        Challenge
        <select value={challengeId} onChange={handleChallengeChange} disabled={Boolean(result)} required>
          <option value={0} disabled>Select challenge</option>
          {challenges.map(renderChallenge)}
        </select>
      </label>
      <label>
        Result
        <select value={status} onChange={handleStatusChange}>
          <option value="completed">Completed</option>
          <option value="won">Won</option>
          <option value="lost">Lost</option>
        </select>
      </label>
      {result ? (
        <>
          <label>Corrected total points<Input name="points" type="number" min={-10000} max={10000} defaultValue={result.points} required /></label>
          <label>Reason for correction<textarea name="reason" required maxLength={500} rows={3} /></label>
        </>
      ) : (
        <div className="score-preview"><span>Points to award</span><strong>{points} pts</strong></div>
      )}
    </FormDialog>
  );
}
