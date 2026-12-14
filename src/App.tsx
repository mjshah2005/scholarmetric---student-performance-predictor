import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  Database,
  GitBranch,
  Menu,
  Plus,
  Sliders,
  X,
} from 'lucide-react';
import { AddStudentModal } from './components/AddStudentModal';
import { ClassificationLab } from './components/ClassificationLab';
import { CohortDataView } from './components/CohortDataView';
import { PredictorWorkspace } from './components/PredictorWorkspace';
import { RegressionLab } from './components/RegressionLab';
import { DEFAULT_PRESET_PROFILES, generateDefaultDataset } from './ml/dataset';
import { predictStudentPerformance, trainMLSuite } from './ml/engine';
import {
  DEFAULT_HYPERPARAMS,
  ModelHyperparams,
  SUBJECT_KEYS,
  StudentFeatures,
  StudentRecord,
  SubjectKey,
} from './ml/types';

type WorkspaceTab = 'predictor' | 'regression' | 'classification' | 'cohort';

const STORAGE_KEY = 'scholarmetric_custom_students_v1';

const NAV_ITEMS: {
  id: WorkspaceTab;
  label: string;
  breadcrumb: string;
  icon: React.ComponentType<{ className?: string }>;
}[] = [
  { id: 'predictor', label: 'Student Predictor', breadcrumb: 'Student Predictor', icon: Sliders },
  { id: 'regression', label: 'Regression Lab', breadcrumb: 'Regression Analysis', icon: Activity },
  { id: 'classification', label: 'Classification Lab', breadcrumb: 'Classification Lab', icon: GitBranch },
  { id: 'cohort', label: 'Cohort Dataset', breadcrumb: 'Cohort Dataset', icon: Database },
];

export default function App() {
  const baseDataset = useMemo(() => generateDefaultDataset(120), []);

  const [customStudents, setCustomStudents] = useState<StudentRecord[]>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (!saved) return [];
      const parsed = JSON.parse(saved);
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  });

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(customStudents));
    } catch {
      // Ignore storage quota errors
    }
  }, [customStudents]);

  const students = useMemo(
    () => [...customStudents, ...baseDataset],
    [customStudents, baseDataset]
  );

  const [activeTab, setActiveTab] = useState<WorkspaceTab>('predictor');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [showAddModal, setShowAddModal] = useState(false);

  const [params, setParams] = useState<ModelHyperparams>(DEFAULT_HYPERPARAMS);
  const [activeFeatures, setActiveFeatures] = useState<StudentFeatures>(
    DEFAULT_PRESET_PROFILES[0].features
  );
  const [activeStudentLabel, setActiveStudentLabel] = useState<string>(
    DEFAULT_PRESET_PROFILES[0].label
  );

  // Train full Regression + Classification + Weak Subject ML suite synchronously (< 20ms)
  const mlSuite = useMemo(() => trainMLSuite(students, params), [students, params]);

  // Live inference for currently inspected student profile
  const activePrediction = useMemo(
    () => predictStudentPerformance(activeFeatures, mlSuite, students, params),
    [activeFeatures, mlSuite, students, params]
  );

  const activeReg =
    params.regressionAlgorithm === 'ridge'
      ? mlSuite.ridgeRegressor
      : mlSuite.gdRegressor;
  const activeCls =
    params.classificationAlgorithm === 'softmax'
      ? mlSuite.softmaxClassifier
      : mlSuite.knnClassifier;

  const handleUpdateParams = (patch: Partial<ModelHyperparams>) => {
    setParams((prev) => ({ ...prev, ...patch }));
  };

  const handleSelectStudentFromCohort = (student: StudentRecord) => {
    setActiveFeatures({
      ...student.features,
      subjectMidterms: { ...student.features.subjectMidterms },
      subjectStudyHours: { ...student.features.subjectStudyHours },
    });
    setActiveStudentLabel(`${student.name} (${student.id})`);
    setActiveTab('predictor');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleSaveStudent = (record: StudentRecord) => {
    setCustomStudents((prev) => [record, ...prev]);
    setActiveStudentLabel(`${record.name} (${record.id})`);
    setShowAddModal(false);
  };

  const handleImportStudents = (records: StudentRecord[]) => {
    setCustomStudents((prev) => [...records, ...prev]);
  };

  const handleResetDataset = () => {
    setCustomStudents([]);
  };

  const predictedSubjectMap = useMemo(() => {
    const out = {} as Record<SubjectKey, number>;
    SUBJECT_KEYS.forEach((k) => {
      const found = activePrediction.subjectDiagnostics.find((d) => d.subject === k);
      out[k] = found ? found.predictedFinal : activeFeatures.subjectMidterms[k];
    });
    return out;
  }, [activePrediction, activeFeatures]);

  const activeNav = NAV_ITEMS.find((item) => item.id === activeTab) ?? NAV_ITEMS[0];

  const renderSidebarContent = () => (
    <div className="flex flex-col h-full justify-between">
      <div>
        <div className="h-14 px-5 flex items-center justify-between border-b border-slate-200">
          <span className="font-display text-base font-bold tracking-tight text-slate-900 whitespace-nowrap">
            ScholarMetric
          </span>
          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            className="lg:hidden p-1.5 text-slate-500 hover:text-slate-900 rounded-md cursor-pointer"
            aria-label="Close navigation"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <nav className="p-3 space-y-1" aria-label="Workspace navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setActiveTab(item.id);
                  setMobileMenuOpen(false);
                }}
                className={`w-full flex items-center gap-2.5 px-3 py-2.5 text-sm font-medium rounded-lg transition-colors whitespace-nowrap cursor-pointer ${
                  isActive
                    ? 'bg-blue-50 text-blue-800'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`}
              >
                <Icon className={`w-4 h-4 shrink-0 ${isActive ? 'text-blue-700' : 'text-slate-400'}`} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Quiet Trained Model Summary */}
      <div className="p-4 border-t border-slate-200 space-y-2.5 text-xs">
        <div className="font-medium text-slate-800">Active Model Summary</div>
        <dl className="space-y-1.5 text-slate-500">
          <div className="flex items-center justify-between">
            <dt>Cohort Size</dt>
            <dd className="font-mono tabular-nums text-slate-900">{students.length} students</dd>
          </div>
          <div className="flex items-center justify-between">
            <dt>Regression Test R²</dt>
            <dd className="font-mono tabular-nums text-slate-900">{activeReg.r2.toFixed(2)}</dd>
          </div>
          <div className="flex items-center justify-between">
            <dt>Classifier Accuracy</dt>
            <dd className="font-mono tabular-nums text-slate-900">
              {(activeCls.accuracy * 100).toFixed(1)}%
            </dd>
          </div>
          <div className="flex items-center justify-between">
            <dt>Weak Cutoff</dt>
            <dd className="font-mono tabular-nums text-slate-900">&lt;{params.weakThreshold}%</dd>
          </div>
        </dl>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-60 lg:fixed lg:inset-y-0 bg-white border-r border-slate-200">
        {renderSidebarContent()}
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/35"
            onClick={() => setMobileMenuOpen(false)}
          />
          <aside className="relative z-10 w-64 max-w-[80vw] bg-white border-r border-slate-200 flex flex-col">
            {renderSidebarContent()}
          </aside>
        </div>
      )}

      {/* Main Content Shell */}
      <div className="flex-1 lg:pl-60 flex flex-col min-w-0">
        {/* Top Bar Contract: Contextual Breadcrumb — Single Primary Action */}
        <header className="sticky top-0 z-20 h-14 bg-white border-b border-slate-200 px-4 sm:px-6 flex items-center justify-between gap-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-1.5 -ml-1.5 text-slate-600 hover:text-slate-900 rounded-md cursor-pointer"
              aria-label="Open navigation"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm truncate">
              <span className="font-display font-semibold text-slate-400 whitespace-nowrap">
                ScholarMetric
              </span>
              <span className="text-slate-300" aria-hidden="true">/</span>
              <span className="font-medium text-slate-900 truncate">
                {activeNav.breadcrumb}
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={() => setShowAddModal(true)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-blue-700 rounded-lg hover:bg-blue-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5" />
            Add Student
          </button>
        </header>

        {/* Active Workspace Viewport */}
        <main className="flex-1 w-full max-w-[1320px] mx-auto px-4 sm:px-6 py-6">
          {activeTab === 'predictor' && (
            <PredictorWorkspace
              features={activeFeatures}
              activeStudentLabel={activeStudentLabel}
              onChangeFeatures={(next, label) => {
                setActiveFeatures(next);
                if (label) setActiveStudentLabel(label);
                else setActiveStudentLabel('Custom Profile');
              }}
              prediction={activePrediction}
              suite={mlSuite}
              students={students}
              params={params}
              onSelectStudentFromCohort={handleSelectStudentFromCohort}
              onSaveAsStudent={() => setShowAddModal(true)}
            />
          )}

          {activeTab === 'regression' && (
            <RegressionLab
              suite={mlSuite}
              params={params}
              onUpdateParams={handleUpdateParams}
            />
          )}

          {activeTab === 'classification' && (
            <ClassificationLab
              suite={mlSuite}
              params={params}
              activeFeatures={activeFeatures}
              onUpdateParams={handleUpdateParams}
            />
          )}

          {activeTab === 'cohort' && (
            <CohortDataView
              students={students}
              suite={mlSuite}
              params={params}
              hasCustomRecords={customStudents.length > 0}
              onSelectStudent={handleSelectStudentFromCohort}
              onImportStudents={handleImportStudents}
              onOpenAddModal={() => setShowAddModal(true)}
              onResetDataset={handleResetDataset}
            />
          )}
        </main>
      </div>

      {showAddModal && (
        <AddStudentModal
          initialFeatures={activeFeatures}
          predictedScore={activePrediction.predictedScore}
          predictedSubjectFinals={predictedSubjectMap}
          nextIndex={students.length}
          onClose={() => setShowAddModal(false)}
          onSave={handleSaveStudent}
        />
      )}
    </div>
  );
}
