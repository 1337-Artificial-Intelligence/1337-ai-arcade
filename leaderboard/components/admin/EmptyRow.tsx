import { TableCell, TableRow } from '@/components/ui/table';

export function EmptyRow({ columns }: { columns: number }) {
  return <TableRow><TableCell colSpan={columns} className="empty">No records found</TableCell></TableRow>;
}
