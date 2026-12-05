import type { ReactNode, FormEvent } from 'react';
import { X } from 'lucide-react';
import { Dialog, DialogContent, DialogTitle } from '@/components/ui/dialog';
import { Button } from '@/components/ui/button';

interface FormDialogProps {
  title: string;
  submitLabel: string;
  busy: boolean;
  error: string;
  disabled?: boolean;
  onClose: () => void;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
  children: ReactNode;
}

export function FormDialog({ title, submitLabel, busy, error, disabled = false, onClose, onSubmit, children }: FormDialogProps) {
  function handleOpenChange(open: boolean) {
    if (!open && !busy) onClose();
  }

  function preventClose(event: { preventDefault: () => void }) {
    if (busy) event.preventDefault();
  }

  return (
    <Dialog open onOpenChange={handleOpenChange}>
      <DialogContent className="modal" aria-describedby={undefined} onEscapeKeyDown={preventClose} onPointerDownOutside={preventClose}>
        <div className="modal-head">
          <DialogTitle>{title}</DialogTitle>
          <Button variant="outline" size="icon" className="icon-btn" onClick={onClose} disabled={busy} aria-label="Close dialog">
            <X size={16} strokeWidth={1.5} />
          </Button>
        </div>
        <form onSubmit={onSubmit}>
          {children}
          {error && <p className="error" role="alert">{error}</p>}
          <div className="modal-actions">
            <Button variant="outline" className="btn btn-outline" type="button" onClick={onClose} disabled={busy}>Cancel</Button>
            <Button className="btn btn-primary" type="submit" disabled={busy || disabled}>
              {busy ? 'Saving…' : submitLabel}
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}
