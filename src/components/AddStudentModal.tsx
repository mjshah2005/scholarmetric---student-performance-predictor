import React, { useState } from 'react';
import { X } from 'lucide-react';
import { clamp, round1, scoreToTier } from '../ml/dataset';
import {
  SUBJECT_KEYS,
  SUBJECT_META,
  StudentFeatures,
  StudentRecord,
  SubjectKey,
} from '../ml/types';

interface AddStudentModalProps {
  initialFeatures: StudentFeatures;
  predictedScore: number;
  predictedSubjectFinals: Record<SubjectKey, number>;
  nextIndex: number;
  onClose: () => void;
  onSave: (record: StudentRecord) => void;
}

export function AddStudentModal({
  initialFeatures,
  predictedScore,
  predictedSubjectFinals,
  nextIndex,
  onClose,
  onSave,
}: AddStudentModalProps) {
  const [name, setName] = useState('');
  const [cohort, setCohort] = useState('Spring 2026 · Section A');
  const [finalScore, setFinalScore] = useState(predictedScore);
  const [error, setError] = useState('');

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = name.trim();
    if (!trimmed) {
      setError('Please enter a student name.');
      return;
    }

    const score = round1(clamp(finalScore, 20, 100));
    const record: StudentRecord = {
      id: `STU-${1001 + nextIndex}`,
      name: trimmed,
      cohort: cohort.trim() || 'Spring 2026 · Section A',
      features: {
        ...initialFeatures,
        subjectMidterms: { ...initialFeatures.subjectMidterms },
        subjectStudyHours: { ...initialFeatures.subjectStudyHours },
      },
      actualFinalScore: score,
      actualSubjectFinals: { ...predictedSubjectFinals },
      actualTier: scoreToTier(score),
      isCustom: true,
    };

    onSave(record);
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="add-student-title"
    >
      <div className="w-full max-w-lg bg-white border border-slate-200 rounded-xl shadow-lg overflow-hidden">
        <div className="flex items-center justify-between px-5 py-4 border-b border-slate-200">
          <h2 id="add-student-title" className="text-base font-semibold text-slate-900">
            Save Student to Cohort Dataset
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 text-slate-400 hover:text-slate-700 rounded-md cursor-pointer"
            aria-label="Close dialog"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="p-5 space-y-4">
          <p className="text-xs text-slate-500">
            Saves the active predictor inputs into the training cohort and immediately retrains all Regression and Classification models.
          </p>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Student Name
              </label>
              <input
                type="text"
                value={name}
                onChange={(e) => {
                  setName(e.target.value);
                  setError('');
                }}
                placeholder="e.g. Elena Vasquez"
                className="w-full px-3 py-2 text-sm bg-white border border-slate-200 rounded-lg focus:outline-none focus:border-blue-600"
                autoFocus
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Cohort / Section
              </label>
              <input
                type="text"
                value={cohort}
                onChange={(e) => setCohort(e.target.value)}
                className="w-full px-3 py-2 text-sm bg-white border border-slate-200 rounded-lg focus:outline-none focus:border-blue-600"
              />
            </div>
          </div>

          <div>
            <div className="flex items-baseline justify-between text-xs mb-1">
              <label className="font-medium text-slate-700">
                Recorded Final Exam Score (Ground Truth)
              </label>
              <span className="font-mono tabular-nums font-semibold text-slate-900">
                {finalScore.toFixed(1)}% · {scoreToTier(finalScore)}
              </span>
            </div>
            <input
              type="range"
              min={25}
              max={100}
              step={0.5}
              value={finalScore}
              onChange={(e) => setFinalScore(parseFloat(e.target.value))}
              className="metric-slider w-full"
            />
          </div>

          <div className="rounded-lg bg-slate-50 border border-slate-200 p-3 text-xs">
            <div className="font-medium text-slate-700 mb-1.5">Snapshot of Subject Midterms</div>
            <div className="grid grid-cols-5 gap-2 font-mono tabular-nums text-slate-600">
              {SUBJECT_KEYS.map((k) => (
                <div key={k}>
                  <div className="font-sans text-[11px] text-slate-500">
                    {SUBJECT_META[k].shortLabel}
                  </div>
                  <div className="font-semibold text-slate-900">
                    {initialFeatures.subjectMidterms[k]}%
                  </div>
                </div>
              ))}
            </div>
          </div>

          {error && <p className="text-xs text-red-700 font-medium">{error}</p>}

          <div className="flex items-center justify-end gap-2 pt-2 border-t border-slate-100">
            <button
              type="button"
              onClick={onClose}
              className="px-4 py-2 text-xs font-medium text-slate-600 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 cursor-pointer"
            >
              Cancel
            </button>
            <button
              type="submit"
              className="px-4 py-2 text-xs font-medium text-white bg-blue-700 rounded-lg hover:bg-blue-800 cursor-pointer"
            >
              Save & Retrain Models
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
