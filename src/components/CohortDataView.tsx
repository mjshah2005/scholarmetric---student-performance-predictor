import React, { useMemo, useRef, useState } from 'react';
import {
  ArrowUpDown,
  Download,
  Plus,
  RotateCcw,
  Search,
  Upload,
} from 'lucide-react';
import { exportStudentsToCsv, parseCsvToStudents } from '../ml/dataset';
import { predictStudentPerformance } from '../ml/engine';
import {
  ModelHyperparams,
  PerformanceTier,
  StudentRecord,
  TIER_ORDER,
  TrainedMLSuite,
} from '../ml/types';
import { TierLabel } from './SemanticTier';

interface CohortDataViewProps {
  students: StudentRecord[];
  suite: TrainedMLSuite;
  params: ModelHyperparams;
  hasCustomRecords: boolean;
  onSelectStudent: (student: StudentRecord) => void;
  onImportStudents: (records: StudentRecord[]) => void;
  onOpenAddModal: () => void;
  onResetDataset: () => void;
}

type SortKey = 'name' | 'actualFinalScore' | 'predictedScore' | 'attendanceRate' | 'weakCount';

export function CohortDataView({
  students,
  suite,
  params,
  hasCustomRecords,
  onSelectStudent,
  onImportStudents,
  onOpenAddModal,
  onResetDataset,
}: CohortDataViewProps) {
  const [query, setQuery] = useState('');
  const [tierFilter, setTierFilter] = useState<'all' | PerformanceTier>('all');
  const [onlyWeak, setOnlyWeak] = useState(false);
  const [sortKey, setSortKey] = useState<SortKey>('predictedScore');
  const [sortAsc, setSortAsc] = useState(false);
  const [importFeedback, setImportFeedback] = useState<{
    type: 'success' | 'error';
    message: string;
  } | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Batch run real ML inference across all students
  const enrichedRows = useMemo(() => {
    return students.map((student) => {
      const pred = predictStudentPerformance(student.features, suite, students, params);
      return {
        student,
        predictedScore: pred.predictedScore,
        predictedTier: pred.predictedTier,
        weakSubjects: pred.weakSubjects,
        weakCount: pred.weakSubjects.length,
      };
    });
  }, [students, suite, params]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return enrichedRows
      .filter((row) => {
        if (tierFilter !== 'all' && row.predictedTier !== tierFilter) return false;
        if (onlyWeak && row.weakCount === 0) return false;
        if (!q) return true;
        return (
          row.student.name.toLowerCase().includes(q) ||
          row.student.id.toLowerCase().includes(q) ||
          row.student.cohort.toLowerCase().includes(q) ||
          row.weakSubjects.some((w) => w.label.toLowerCase().includes(q))
        );
      })
      .sort((a, b) => {
        let cmp = 0;
        if (sortKey === 'name') cmp = a.student.name.localeCompare(b.student.name);
        else if (sortKey === 'actualFinalScore')
          cmp = a.student.actualFinalScore - b.student.actualFinalScore;
        else if (sortKey === 'predictedScore') cmp = a.predictedScore - b.predictedScore;
        else if (sortKey === 'attendanceRate')
          cmp = a.student.features.attendanceRate - b.student.features.attendanceRate;
        else if (sortKey === 'weakCount') cmp = a.weakCount - b.weakCount;
        return sortAsc ? cmp : -cmp;
      });
  }, [enrichedRows, query, tierFilter, onlyWeak, sortKey, sortAsc]);

  const cohortStats = useMemo(() => {
    const withWeak = enrichedRows.filter((r) => r.weakCount > 0).length;
    const atRisk = enrichedRows.filter((r) => r.predictedTier === 'At-Risk').length;
    const avgPred =
      enrichedRows.reduce((s, r) => s + r.predictedScore, 0) / Math.max(1, enrichedRows.length);
    return { withWeak, atRisk, avgPred };
  }, [enrichedRows]);

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) setSortAsc((prev) => !prev);
    else {
      setSortKey(key);
      setSortAsc(key === 'name');
    }
  };

  const handleExportCsv = () => {
    const csv = exportStudentsToCsv(students);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'scholarmetric_student_cohort.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === 'string' ? reader.result : '';
      const { records, error } = parseCsvToStudents(text);
      if (error || records.length === 0) {
        setImportFeedback({
          type: 'error',
          message: error ?? 'No valid student rows found in CSV.',
        });
      } else {
        onImportStudents(records);
        setImportFeedback({
          type: 'success',
          message: `Imported ${records.length} student record${records.length === 1 ? '' : 's'} and retrained all models.`,
        });
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  return (
    <div className="space-y-6">
      {/* Header & Data Actions */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-slate-900">
            Student Cohort & Batch Predictions
          </h1>
          <p className="mt-0.5 text-sm text-slate-500">
            {students.length} total records · Avg predicted{' '}
            <span className="font-mono text-slate-800">{cohortStats.avgPred.toFixed(1)}%</span> ·{' '}
            <span className="font-mono text-red-700">{cohortStats.withWeak}</span> with ≥1 weak subject ·{' '}
            <span className="font-mono text-red-700">{cohortStats.atRisk}</span> At-Risk
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={handleFileChange}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5" />
            Import CSV
          </button>
          <button
            type="button"
            onClick={handleExportCsv}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Export CSV
          </button>
          {hasCustomRecords && (
            <button
              type="button"
              onClick={onResetDataset}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-600 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset Default
            </button>
          )}
          <button
            type="button"
            onClick={onOpenAddModal}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-blue-700 rounded-lg hover:bg-blue-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5" />
            Add Student
          </button>
        </div>
      </div>

      {importFeedback && (
        <div
          className={`rounded-lg border px-4 py-3 text-xs flex items-center justify-between ${
            importFeedback.type === 'success'
              ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
              : 'bg-red-50 border-red-200 text-red-800'
          }`}
        >
          <span>{importFeedback.message}</span>
          <button
            type="button"
            onClick={() => setImportFeedback(null)}
            className="font-medium underline ml-4 cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Search & Filter Controls */}
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="p-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
          <div className="relative flex-1 min-w-[220px] max-w-sm">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search student, ID, cohort, or weak subject..."
              className="w-full pl-9 pr-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg text-slate-900 placeholder:text-slate-400 focus:outline-none focus:border-blue-600 focus:bg-white"
            />
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-1 rounded-lg bg-slate-100 p-1">
              {(['all', ...TIER_ORDER] as const).map((tier) => (
                <button
                  key={tier}
                  type="button"
                  onClick={() => setTierFilter(tier)}
                  className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    tierFilter === tier
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {tier === 'all' ? 'All Tiers' : tier}
                </button>
              ))}
            </div>

            <label className="inline-flex items-center gap-2 text-xs text-slate-700 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={onlyWeak}
                onChange={(e) => setOnlyWeak(e.target.checked)}
                className="rounded border-slate-300 text-blue-700 focus:ring-blue-600"
              />
              Weak subjects only
            </label>
          </div>
        </div>

        {/* High-Density Cohort Table */}
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/70 text-slate-500">
                <th className="py-2.5 pl-4 pr-3 font-medium">
                  <button
                    type="button"
                    onClick={() => toggleSort('name')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer"
                  >
                    Student
                    <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2.5 px-3 font-medium">Cohort</th>
                <th className="py-2.5 px-3 font-medium text-right">
                  <button
                    type="button"
                    onClick={() => toggleSort('attendanceRate')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer"
                  >
                    Attend.
                    <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2.5 px-3 font-medium text-right">
                  <button
                    type="button"
                    onClick={() => toggleSort('actualFinalScore')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer"
                  >
                    Actual
                    <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2.5 px-3 font-medium text-right">
                  <button
                    type="button"
                    onClick={() => toggleSort('predictedScore')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer"
                  >
                    Predicted
                    <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2.5 px-3 font-medium">Predicted Tier</th>
                <th className="py-2.5 px-3 font-medium">
                  <button
                    type="button"
                    onClick={() => toggleSort('weakCount')}
                    className="inline-flex items-center gap-1 hover:text-slate-900 cursor-pointer"
                  >
                    Identified Weak Subjects (&lt;{params.weakThreshold}%)
                    <ArrowUpDown className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-2.5 pl-3 pr-4 font-medium text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filtered.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-10 text-center text-slate-500">
                    No students match the current search or tier filter.
                  </td>
                </tr>
              ) : (
                filtered.map(({ student, predictedScore, predictedTier, weakSubjects }) => (
                  <tr
                    key={student.id}
                    onClick={() => onSelectStudent(student)}
                    className="hover:bg-blue-50/40 transition-colors cursor-pointer"
                  >
                    <td className="py-2.5 pl-4 pr-3 whitespace-nowrap">
                      <div className="font-medium text-slate-900">{student.name}</div>
                      <div className="font-mono text-[11px] text-slate-400">{student.id}</div>
                    </td>
                    <td className="py-2.5 px-3 text-slate-600 whitespace-nowrap">
                      {student.cohort}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                      {student.features.attendanceRate}%
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">
                      {student.actualFinalScore.toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums font-semibold text-slate-900">
                      {predictedScore.toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap">
                      <TierLabel tier={predictedTier} />
                    </td>
                    <td className="py-2.5 px-3 text-slate-700">
                      {weakSubjects.length > 0 ? (
                        <span className="text-red-700 font-medium">
                          {weakSubjects
                            .map((w) => `${w.shortLabel} (${w.predictedFinal.toFixed(0)}%)`)
                            .join(' · ')}
                        </span>
                      ) : (
                        <span className="text-slate-400">None flagged</span>
                      )}
                    </td>
                    <td className="py-2.5 pl-3 pr-4 text-right whitespace-nowrap">
                      <span className="text-blue-700 font-medium hover:underline">
                        Inspect
                      </span>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        <div className="px-4 py-2.5 border-t border-slate-200 bg-slate-50/50 flex items-center justify-between text-xs text-slate-500">
          <span>
            Showing <span className="font-mono text-slate-800">{filtered.length}</span> of{' '}
            <span className="font-mono text-slate-800">{students.length}</span> students
          </span>
          <span>Click any row to open full subject diagnostics in Predictor</span>
        </div>
      </section>
    </div>
  );
}
