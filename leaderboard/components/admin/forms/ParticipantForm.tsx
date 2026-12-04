import type { FormEvent } from 'react';
import { Input } from '@/components/ui/input';
import type { Participant } from '@/lib/types';
import { FormDialog } from './FormDialog';
import type { CommonFormProps } from './types';

interface ParticipantFormProps extends CommonFormProps {
  participant?: Participant;
}

export function ParticipantForm({ participant, busy, error, onClose, save }: ParticipantFormProps) {
  const title = participant ? 'Edit participant' : 'Register participant';

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const body = {
      action: 'participant.save',
      id: participant?.id,
      name: form.get('name'),
      nickname: form.get('nickname'),
      active: form.get('active') === 'on',
    };
    void save(body, 'Participant saved.');
  }

  return (
    <FormDialog title={title} submitLabel="Save participant" busy={busy} error={error} onClose={onClose} onSubmit={handleSubmit}>
      <label>
        Full name
        <Input autoFocus name="name" defaultValue={participant?.name} maxLength={80} required placeholder="Participant name" />
      </label>
      <label>
        Public nickname
        <Input name="nickname" defaultValue={participant?.nickname} maxLength={40} required placeholder="Player tag" />
      </label>
      <label className="check-label">
        <input name="active" type="checkbox" defaultChecked={participant ? Boolean(participant.active) : true} /> Active participant
      </label>
    </FormDialog>
  );
}
