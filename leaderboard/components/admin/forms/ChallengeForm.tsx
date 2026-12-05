import type { FormEvent } from 'react';
import { Input } from '@/components/ui/input';
import type { Challenge } from '@/lib/types';
import { FormDialog } from './FormDialog';
import type { CommonFormProps } from './types';

interface ChallengeFormProps extends CommonFormProps {
  challenge?: Challenge;
}

export function ChallengeForm({ challenge, busy, error, onClose, save }: ChallengeFormProps) {
  const title = challenge ? 'Edit challenge' : 'Add challenge';

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const body = {
      action: 'challenge.save',
      id: challenge?.id,
      name: form.get('name'),
      description: form.get('description'),
      completed_points: Number(form.get('completed')),
      won_points: Number(form.get('won')),
      lost_points: Number(form.get('lost')),
      active: form.get('active') === 'on',
    };
    void save(body, 'Challenge saved.');
  }

  return (
    <FormDialog title={title} submitLabel="Save challenge" busy={busy} error={error} onClose={onClose} onSubmit={handleSubmit}>
      <label>Challenge name<Input autoFocus name="name" defaultValue={challenge?.name} required maxLength={80} /></label>
      <label>Description<textarea name="description" defaultValue={challenge?.description ?? ''} maxLength={500} rows={3} /></label>
      <div className="field-grid">
        <label>Completed points<Input name="completed" type="number" min={0} max={10000} required defaultValue={challenge?.completed_points ?? 50} /></label>
        <label>Won points<Input name="won" type="number" min={0} max={10000} required defaultValue={challenge?.won_points ?? 100} /></label>
        <label>Lost points<Input name="lost" type="number" min={0} max={10000} required defaultValue={challenge?.lost_points ?? 0} /></label>
      </div>
      <label className="check-label"><input type="checkbox" name="active" defaultChecked={challenge ? Boolean(challenge.active) : true} /> Challenge enabled</label>
      <small className="muted">Rule changes affect new results only</small>
    </FormDialog>
  );
}
