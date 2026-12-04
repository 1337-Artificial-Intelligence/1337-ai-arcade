import { Search } from 'lucide-react';
import { Input } from '@/components/ui/input';
import type { ChangeEvent } from 'react';

interface RecordFiltersProps {
  query: string;
  filter: string;
  scores: boolean;
  onQueryChange: (query: string) => void;
  onFilterChange: (filter: string) => void;
}

export function RecordFilters({ query, filter, scores, onQueryChange, onFilterChange }: RecordFiltersProps) {
  const options = scores ? ['completed', 'won', 'lost'] : ['active', 'inactive'];

  function handleSearch(event: ChangeEvent<HTMLInputElement>) {
    onQueryChange(event.target.value);
  }

  function handleFilter(event: ChangeEvent<HTMLSelectElement>) {
    onFilterChange(event.target.value);
  }

  function renderOption(option: string) {
    const label = option.charAt(0).toUpperCase() + option.slice(1);
    return <option key={option} value={option}>{label}</option>;
  }

  return (
    <div className="admin-tools">
      <label className="search">
        <Search size={16} strokeWidth={1.5} />
        <Input aria-label="Search records" value={query} onChange={handleSearch} placeholder="Search records" />
      </label>
      <select aria-label="Filter records" value={filter} onChange={handleFilter}>
        <option value="all">All records</option>
        {options.map(renderOption)}
      </select>
    </div>
  );
}
