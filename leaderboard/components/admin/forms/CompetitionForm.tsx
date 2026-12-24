import type { FormEvent } from 'react';
import { Input } from '@/components/ui/input';
import type { Department } from '@/lib/types';
import type { Editor } from '../types';
import { FormDialog } from './FormDialog';
import type { CommonFormProps } from './types';

interface Props extends CommonFormProps {
  editor: Extract<Editor, { kind: 'department' | 'game' | 'adjustment' | 'reset' }>;
  departments: Department[];
}

export function CompetitionForm({ editor, departments, save, ...dialog }: Props) {
  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const record = {
      id: editor.item?.id,
      name: form.get('name'),
      active: form.get('active') === 'on',
    };
    switch (editor.kind) {
      case 'department':
        return void save({ action: 'department.save', ...record }, 'Department saved.');
      case 'game':
        return void save({
          action: 'game.save', ...record,
          completedPoints: Number(form.get('completed')),
          wonPoints: Number(form.get('won')),
        }, 'Game saved.');
      case 'adjustment':
        return void save({
          action: 'points.adjust',
          departmentId: Number(form.get('department')),
          points: Number(form.get('points')),
          reason: form.get('reason'),
        }, 'Points adjusted.');
      case 'reset':
        return void save({ action: 'competition.reset', confirm: form.get('confirm') }, 'Competition reset.');
    }
  }

  if (editor.kind === 'reset') {
    return (
      <FormDialog {...dialog} title="Reset competition" submitLabel="Reset scores" onSubmit={handleSubmit}>
        <p>Reset points, completions and wins for every department. Open sessions will be abandoned. History stays available.</p>
        <label>Type RESET to confirm
          <Input name="confirm" required pattern="RESET" autoComplete="off" autoFocus />
        </label>
      </FormDialog>
    );
  }

  if (editor.kind === 'adjustment') {
    return (
      <FormDialog {...dialog} title="Adjust points" submitLabel="Apply adjustment" onSubmit={handleSubmit}>
        <label>Department
          <select name="department" defaultValue={editor.item?.id} required>
            {departments.map(d => <option key={d.id} value={d.id}>{d.name}</option>)}
          </select>
        </label>
        <label>Points
          <Input name="points" type="number" min={-10000} max={10000} required autoFocus />
        </label>
        <small className="muted">Use a negative number to deduct points.</small>
        <label>Reason<textarea name="reason" required maxLength={500} rows={3} /></label>
      </FormDialog>
    );
  }

  const game = editor.kind === 'game' ? editor.item : undefined;
  const label = editor.kind === 'game' ? 'game' : 'department';
  const title = editor.item ? `Edit ${label}` : editor.kind === 'game' ? 'Register game' : 'Add department';
  return (
    <FormDialog {...dialog} title={title} submitLabel={`Save ${label}`} onSubmit={handleSubmit}>
      <label>Name<Input name="name" required maxLength={80} defaultValue={editor.item?.name} autoFocus /></label>
      {editor.kind === 'game' && (
        <>
          <div className="field-grid">
            <label>Completion points
              <Input name="completed" type="number" required min={0} max={10000} defaultValue={game?.completedPoints ?? 50} />
            </label>
            <label>Victory points
              <Input name="won" type="number" required min={0} max={10000} defaultValue={game?.wonPoints ?? 100} />
            </label>
          </div>
          <small className="muted">A win awards victory points only. Changes apply to new sessions.</small>
        </>
      )}
      <label className="check-label">
        <input type="checkbox" name="active" defaultChecked={editor.item ? Boolean(editor.item.active) : true} />
        Enabled
      </label>
    </FormDialog>
  );
}
