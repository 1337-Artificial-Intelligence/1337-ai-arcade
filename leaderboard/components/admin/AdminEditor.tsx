import type { AdminData } from '@/lib/types';
import type { Editor } from './types';
import type { CommonFormProps } from './forms/types';
import { CompetitionForm } from './forms/CompetitionForm';
import { ParticipantForm } from './forms/ParticipantForm';
import { ChallengeForm } from './forms/ChallengeForm';
import { ScoreForm } from './forms/ScoreForm';

interface AdminEditorProps extends CommonFormProps {
  editor: Editor;
  data: AdminData;
}

export function AdminEditor({ editor, data, busy, error, onClose, save }: AdminEditorProps) {
  switch (editor.kind) {
    case 'department':
    case 'game':
    case 'adjustment':
    case 'reset':
      return <CompetitionForm editor={editor} departments={data.competition.departments} busy={busy} error={error} onClose={onClose} save={save} />;
    case 'participant':
      return <ParticipantForm participant={editor.item} busy={busy} error={error} onClose={onClose} save={save} />;
    case 'challenge':
      return <ChallengeForm challenge={editor.item} busy={busy} error={error} onClose={onClose} save={save} />;
    case 'score':
      return <ScoreForm data={data} result={editor.item} busy={busy} error={error} onClose={onClose} save={save} />;
  }
}
