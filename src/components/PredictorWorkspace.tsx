import React, { useMemo, useState } from 'react';
import { ArrowRight, RotateCcw, SlidersHorizontal, Sparkles } from 'lucide-react';
import { DEFAULT_PRESET_PROFILES, clamp, round1 } from '../ml/dataset';
import { predictStudentPerformance } from '../ml/engine';
import {
  ModelHyperparams,
  SUBJECT_KEYS,
  SUBJECT_META,
  StudentFeatures,
  StudentPrediction,
  StudentRecord,
  SubjectKey,
  TIER_ORDER,
  TrainedMLSuite,
} from '../ml/types';
import { SeverityLabel, TIER_STYLE, TierLabel } from './SemanticTier';
import { FeatureContributionChart, SubjectDiagnosticChart } from './charts/Charts';

interface PredictorWorkspaceProps {
  features: StudentFeatures;
  activeStudentLabel: string;
  onChangeFeatures: (next: StudentFeatures, label?: string) => void;
  prediction: StudentPrediction;
  suite: TrainedMLSuite;
  students: StudentRecord[];
  params: ModelHyperparams;
  onSelectStudentFromCohort: (student: StudentRecord) => void;
  onSaveAsStudent: () => void;
}

function SliderRow({
  label,
  value,
  min,
  max,
  step,
  unit,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit: string;
  onChange: (val: number) => void;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-baseline justify-between gap-2 text-xs">
        <label className="font-medium text-slate-700">{label}</label>
        <span className="font-mono tabular-nums font-medium text-slate-900">
          {step < 0.1 ? value.toFixed(2) : step < 1 ? value.toFixed(1) : value}{' '}
          <span className="text-slate-400 font-normal">{unit}</span>
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="metric-slider w-full"
        aria-label={label}
      />
    </div>
  );
}

export function PredictorWorkspace({
  features,
  activeStudentLabel,
  onChangeFeatures,
  prediction,
  suite,
  students,
  params,
  onSelectStudentFromCohort,
  onSaveAsStudent,
}: PredictorWorkspaceProps) {
  const [selectedSubject, setSelectedSubject] = useState<string | null>(
    prediction.weakSubjects[0]?.subject ?? prediction.subjectDiagnostics[0]?.subject ?? null
  );
  const [showIntervention, setShowIntervention] = useState(false);

  const activeReg =
    params.regressionAlgorithm === 'ridge' ? suite.ridgeRegressor : suite.gdRegressor;
  const activeCls =
    params.classificationAlgorithm === 'softmax' ? suite.softmaxClassifier : suite.knnClassifier;

  // Counterfactual Intervention Simulator: compute targeted uplift on weak subjects
  const counterfactual = useMemo(() => {
    const nextSubjectHours = { ...features.subjectStudyHours };
    const nextMidterms = { ...features.subjectMidterms };
    const targets =
      prediction.weakSubjects.length > 0
        ? prediction.weakSubjects
        : prediction.subjectDiagnostics.slice(0, 1);

    let addedHours = 0;
    targets.forEach((d) => {
      const add = round1(Math.min(3.0, Math.max(1.5, d.gapToMastery / 5 + 1.2)));
      nextSubjectHours[d.subject] = round1(clamp(nextSubjectHours[d.subject] + add, 0.4, 12));
      // Modest mastery improvement from remediation quizzes
      nextMidterms[d.subject] = round1(clamp(nextMidterms[d.subject] + 7.5, 20, 100));
      addedHours += add;
    });

    const nextFeatures: StudentFeatures = {
      ...features,
      studyHoursPerWeek: round1(clamp(features.studyHoursPerWeek + addedHours, 2, 35)),
      attendanceRate: round1(clamp(Math.max(features.attendanceRate, 86), 45, 100)),
      assignmentCompletion: round1(clamp(Math.max(features.assignmentCompletion, 85), 35, 100)),
      sleepHours: features.sleepHours < 6.8 ? 7.2 : features.sleepHours,
      practiceTestsTaken: Math.min(15, features.practiceTestsTaken + 3),
      subjectStudyHours: nextSubjectHours,
      subjectMidterms: nextMidterms,
    };

    const nextPred = predictStudentPerformance(nextFeatures, suite, students, params);
    return {
      nextFeatures,
      nextPred,
      scoreGain: round1(nextPred.predictedScore - prediction.predictedScore),
      resolvedCount: Math.max(0, prediction.weakSubjects.length - nextPred.weakSubjects.length),
      targetNames: targets.map((t) => t.shortLabel),
      addedHours: round1(addedHours),
    };
  }, [features, prediction, suite, students, params]);

  const updateField = <K extends keyof StudentFeatures>(key: K, val: StudentFeatures[K]) => {
    onChangeFeatures({ ...features, [key]: val });
  };

  const updateSubjectMidterm = (subject: SubjectKey, val: number) => {
    onChangeFeatures({
      ...features,
      subjectMidterms: { ...features.subjectMidterms, [subject]: val },
    });
  };

  const updateSubjectHours = (subject: SubjectKey, val: number) => {
    const nextHours = { ...features.subjectStudyHours, [subject]: val };
    const total = round1(
      clamp(
        SUBJECT_KEYS.reduce((s, k) => s + nextHours[k], 0),
        2,
        35
      )
    );
    onChangeFeatures({
      ...features,
      studyHoursPerWeek: total,
      subjectStudyHours: nextHours,
    });
  };

  const focusedDiagnostic =
    prediction.subjectDiagnostics.find((d) => d.subject === selectedSubject) ??
    prediction.subjectDiagnostics[0];

  return (
    <div className="space-y-6">
      {/* Preset Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div className="min-w-0">
          <h1 className="text-xl font-bold tracking-tight text-slate-900">
            Student Performance Predictor
          </h1>
          <p className="mt-0.5 text-sm text-slate-500">
            Active profile: <span className="font-medium text-slate-800">{activeStudentLabel}</span>
            <span className="mx-2 text-slate-300" aria-hidden="true">·</span>
            {params.regressionAlgorithm === 'ridge' ? 'Ridge Regression' : 'Gradient Descent'} +{' '}
            {params.classificationAlgorithm === 'softmax' ? 'Softmax Classifier' : `${params.knnK}-NN Classifier`}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1 rounded-lg bg-slate-100 p-1">
            {DEFAULT_PRESET_PROFILES.map((preset) => {
              const isActive = activeStudentLabel === preset.label;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => {
                    onChangeFeatures(preset.features, preset.label);
                    setShowIntervention(false);
                  }}
                  className={`px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    isActive
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {preset.label.split(' ')[0]} {preset.label.split(' ')[1]}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={onSaveAsStudent}
            className="px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Save to Cohort
          </button>
        </div>
      </div>

      {/* Main Two-Zone ML Workbench */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* LEFT ZONE: Input Parameters & Subject Scores */}
        <section className="xl:col-span-5 bg-white border border-slate-200 rounded-xl p-5 space-y-6">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <SlidersHorizontal className="w-4 h-4 text-slate-500" />
              <h2 className="text-sm font-semibold text-slate-900">Academic & Behavioral Inputs</h2>
            </div>
            <button
              type="button"
              onClick={() =>
                onChangeFeatures(
                  DEFAULT_PRESET_PROFILES[0].features,
                  DEFAULT_PRESET_PROFILES[0].label
                )
              }
              className="inline-flex items-center gap-1 text-xs font-medium text-slate-500 hover:text-slate-800 transition-colors whitespace-nowrap cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-5 gap-y-4">
            <SliderRow
              label="Weekly Study Hours"
              value={features.studyHoursPerWeek}
              min={2}
              max={35}
              step={0.5}
              unit="hrs"
              onChange={(v) => updateField('studyHoursPerWeek', v)}
            />
            <SliderRow
              label="Attendance Rate"
              value={features.attendanceRate}
              min={45}
              max={100}
              step={1}
              unit="%"
              onChange={(v) => updateField('attendanceRate', v)}
            />
            <SliderRow
              label="Assignment Completion"
              value={features.assignmentCompletion}
              min={35}
              max={100}
              step={1}
              unit="%"
              onChange={(v) => updateField('assignmentCompletion', v)}
            />
            <SliderRow
              label="Previous GPA"
              value={features.previousGpa}
              min={1.5}
              max={4.0}
              step={0.05}
              unit="GPA"
              onChange={(v) => updateField('previousGpa', v)}
            />
            <SliderRow
              label="Avg Sleep Duration"
              value={features.sleepHours}
              min={4.5}
              max={9.5}
              step={0.1}
              unit="hrs"
              onChange={(v) => updateField('sleepHours', v)}
            />
            <SliderRow
              label="Practice Tests Taken"
              value={features.practiceTestsTaken}
              min={0}
              max={15}
              step={1}
              unit="tests"
              onChange={(v) => updateField('practiceTestsTaken', v)}
            />
          </div>

          <div className="border-t border-slate-200 pt-5">
            <div className="flex items-baseline justify-between mb-3.5">
              <h3 className="text-sm font-semibold text-slate-900">
                Subject Midterms & Study Allocation
              </h3>
              <span className="text-xs font-mono text-slate-500">5 core courses</span>
            </div>

            <div className="divide-y divide-slate-100">
              {SUBJECT_KEYS.map((subject) => {
                const meta = SUBJECT_META[subject];
                const diag = prediction.subjectDiagnostics.find((d) => d.subject === subject);
                return (
                  <div key={subject} className="py-3 first:pt-0 last:pb-0">
                    <div className="flex items-center justify-between text-xs mb-2">
                      <div>
                        <span className="font-semibold text-slate-800">{meta.label}</span>
                        <span className="ml-2 font-mono text-slate-400">{meta.code}</span>
                      </div>
                      {diag && <SeverityLabel severity={diag.severity} className="text-xs" />}
                    </div>

                    <div className="grid grid-cols-2 gap-4">
                      <SliderRow
                        label="Midterm Score"
                        value={features.subjectMidterms[subject]}
                        min={20}
                        max={100}
                        step={1}
                        unit="%"
                        onChange={(v) => updateSubjectMidterm(subject, v)}
                      />
                      <SliderRow
                        label="Study Allocation"
                        value={features.subjectStudyHours[subject]}
                        min={0.4}
                        max={10}
                        step={0.2}
                        unit="hrs"
                        onChange={(v) => updateSubjectHours(subject, v)}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </section>

        {/* RIGHT ZONE: Live Regression, Classification & Weak Subject Diagnostics */}
        <div className="xl:col-span-7 space-y-6">
          {/* Primary Prediction Summary Panel */}
          <section className="bg-white border border-slate-200 rounded-xl p-5">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6 md:divide-x md:divide-slate-200">
              {/* Regression Output */}
              <div className="space-y-1.5">
                <p className="text-xs font-medium text-slate-500">
                  Regression · Predicted Final
                </p>
                <div className="flex items-baseline gap-2.5">
                  <span className="text-3xl font-bold font-mono tabular-nums tracking-tight text-slate-900">
                    {prediction.predictedScore.toFixed(1)}%
                  </span>
                  <span className="text-xs font-mono tabular-nums text-slate-500">
                    GPA {prediction.predictedGpa.toFixed(2)}
                  </span>
                </div>
                <p className="text-xs font-mono tabular-nums text-slate-500">
                  90% CI: {prediction.confidenceLow.toFixed(1)}–{prediction.confidenceHigh.toFixed(1)}% · R² {activeReg.r2.toFixed(2)}
                </p>
              </div>

              {/* Classification Output */}
              <div className="md:pl-6 space-y-1.5">
                <p className="text-xs font-medium text-slate-500">
                  Classification · Academic Tier
                </p>
                <div className="flex items-baseline justify-between gap-2">
                  <TierLabel tier={prediction.predictedTier} className="text-lg font-bold" />
                  <span className="text-xs font-mono tabular-nums text-slate-500">
                    {Math.round(prediction.tierProbabilities[prediction.predictedTier] * 100)}% conf.
                  </span>
                </div>
                <p className="text-xs font-mono tabular-nums text-slate-500">
                  Test Acc {(activeCls.accuracy * 100).toFixed(1)}% · F1 {activeCls.macroF1.toFixed(2)}
                </p>
              </div>

              {/* Weak Subject Alert Output */}
              <div className="md:pl-6 space-y-1.5">
                <p className="text-xs font-medium text-slate-500">
                  Weak Subject Detection (&lt;{params.weakThreshold}%)
                </p>
                <div className="flex items-baseline gap-2">
                  <span
                    className={`text-2xl font-bold font-mono tabular-nums ${
                      prediction.weakSubjects.length > 0 ? 'text-red-700' : 'text-emerald-700'
                    }`}
                  >
                    {prediction.weakSubjects.length}
                  </span>
                  <span className="text-sm font-medium text-slate-700">
                    {prediction.weakSubjects.length === 1 ? 'subject flagged' : 'subjects flagged'}
                  </span>
                </div>
                <p className="text-xs text-slate-600 truncate">
                  {prediction.weakSubjects.length > 0
                    ? prediction.weakSubjects.map((w) => w.shortLabel).join(' · ')
                    : 'All subjects above mastery cutoff'}
                </p>
              </div>
            </div>

            {/* 4-Class Softmax / k-NN Probability Distribution Bar */}
            <div className="mt-5 pt-4 border-t border-slate-100">
              <div className="flex items-center justify-between text-xs mb-2">
                <span className="font-medium text-slate-700">
                  Classification Class Probabilities
                </span>
                <span className="font-mono text-slate-500">
                  {params.classificationAlgorithm === 'softmax'
                    ? 'Multinomial Logistic Regression (Softmax)'
                    : `Distance-Weighted ${params.knnK}-Nearest Neighbors`}
                </span>
              </div>

              <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                {TIER_ORDER.map((tier) => {
                  const pct = Math.max(0, prediction.tierProbabilities[tier] * 100);
                  if (pct < 0.5) return null;
                  return (
                    <div
                      key={tier}
                      style={{
                        width: `${pct}%`,
                        backgroundColor: TIER_STYLE[tier].fill,
                      }}
                      title={`${tier}: ${pct.toFixed(1)}%`}
                    />
                  );
                })}
              </div>

              <div className="mt-2 grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
                {TIER_ORDER.map((tier) => (
                  <div key={tier} className="flex items-center justify-between gap-2">
                    <TierLabel tier={tier} className="text-xs" />
                    <span className="font-mono tabular-nums text-slate-700">
                      {(prediction.tierProbabilities[tier] * 100).toFixed(0)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </section>

          {/* Weak Subject Identification & Diagnostic Chart */}
          <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Subject-Level Regression & Weak Subject Diagnosis
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Per-course Ridge Regressor + Binary Logistic Weakness Classifier · Sorted weakest first
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShowIntervention((prev) => !prev)}
                className={`inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  showIntervention
                    ? 'bg-slate-900 text-white hover:bg-slate-800'
                    : 'bg-blue-700 text-white hover:bg-blue-800'
                }`}
              >
                <Sparkles className="w-3.5 h-3.5" />
                {showIntervention ? 'Hide Intervention Plan' : 'Simulate Intervention'}
              </button>
            </div>

            {/* Counterfactual Study Plan Simulation Drawer */}
            {showIntervention && (
              <div className="rounded-lg bg-blue-50/70 border border-blue-200 p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-900">
                      Counterfactual Intervention Simulation
                    </h3>
                    <p className="text-xs text-slate-600 mt-0.5">
                      Adding +{counterfactual.addedHours} hrs/wk focused on{' '}
                      <span className="font-medium text-slate-900">
                        {counterfactual.targetNames.join(' & ')}
                      </span>
                      , lifting attendance to ≥86%, assignments to ≥85%, and +3 practice tests.
                    </p>
                  </div>

                  <button
                    type="button"
                    onClick={() => {
                      onChangeFeatures(
                        counterfactual.nextFeatures,
                        `${activeStudentLabel} (Intervened)`
                      );
                      setShowIntervention(false);
                    }}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    Apply to Inputs
                    <ArrowRight className="w-3.5 h-3.5" />
                  </button>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-2 border-t border-blue-200/70 text-xs">
                  <div>
                    <span className="text-slate-500">Projected Final Score</span>
                    <div className="mt-0.5 font-mono tabular-nums text-sm font-semibold text-slate-900">
                      {prediction.predictedScore.toFixed(1)}% →{' '}
                      <span className="text-emerald-700">
                        {counterfactual.nextPred.predictedScore.toFixed(1)}%
                      </span>{' '}
                      <span className="text-xs font-normal text-emerald-700">
                        (+{Math.max(0, counterfactual.scoreGain).toFixed(1)} pts)
                      </span>
                    </div>
                  </div>
                  <div>
                    <span className="text-slate-500">Projected Classification</span>
                    <div className="mt-0.5 flex items-center gap-2 text-sm">
                      <TierLabel tier={prediction.predictedTier} />
                      <span className="text-slate-400">→</span>
                      <TierLabel tier={counterfactual.nextPred.predictedTier} />
                    </div>
                  </div>
                  <div>
                    <span className="text-slate-500">Weak Subjects Remaining</span>
                    <div className="mt-0.5 font-mono tabular-nums text-sm font-semibold text-slate-900">
                      {prediction.weakSubjects.length} →{' '}
                      <span className="text-emerald-700">
                        {counterfactual.nextPred.weakSubjects.length}
                      </span>{' '}
                      <span className="text-xs font-normal text-slate-500">
                        ({counterfactual.resolvedCount} resolved)
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            )}

            <SubjectDiagnosticChart
              diagnostics={prediction.subjectDiagnostics}
              weakThreshold={params.weakThreshold}
              selectedSubject={selectedSubject}
              onSelectSubject={setSelectedSubject}
            />

            {/* Diagnostic Table for All 5 Subjects */}
            <div className="overflow-x-auto border-t border-slate-200 pt-4">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3 font-medium">Subject</th>
                    <th className="py-2 px-2 font-medium text-right">Predicted</th>
                    <th className="py-2 px-2 font-medium text-right">vs Cohort</th>
                    <th className="py-2 px-2 font-medium text-right">P(Weak)</th>
                    <th className="py-2 px-2 font-medium">Status</th>
                    <th className="py-2 pl-3 font-medium">Primary Diagnostic Driver</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {prediction.subjectDiagnostics.map((d) => {
                    const isFocused = focusedDiagnostic?.subject === d.subject;
                    return (
                      <tr
                        key={d.subject}
                        onClick={() => setSelectedSubject(d.subject)}
                        className={`cursor-pointer transition-colors ${
                          isFocused ? 'bg-blue-50/60' : 'hover:bg-slate-50'
                        }`}
                      >
                        <td className="py-2.5 pr-3 font-medium text-slate-900 whitespace-nowrap">
                          {d.label}
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono tabular-nums font-semibold text-slate-900">
                          {d.predictedFinal.toFixed(1)}%
                        </td>
                        <td
                          className={`py-2.5 px-2 text-right font-mono tabular-nums ${
                            d.deltaFromCohort >= 0 ? 'text-emerald-700' : 'text-red-700'
                          }`}
                        >
                          {d.deltaFromCohort >= 0 ? '+' : ''}
                          {d.deltaFromCohort.toFixed(1)}
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono tabular-nums text-slate-700">
                          {Math.round(d.weakProbability * 100)}%
                        </td>
                        <td className="py-2.5 px-2">
                          <SeverityLabel severity={d.severity} />
                        </td>
                        <td className="py-2.5 pl-3 text-slate-600">{d.primaryDriver}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {focusedDiagnostic && (
              <div className="border-t border-slate-100 pt-3 flex flex-wrap items-baseline justify-between gap-2 text-xs">
                <div>
                  <span className="font-semibold text-slate-900">
                    Recommended Action ({focusedDiagnostic.label}):
                  </span>{' '}
                  <span className="text-slate-600">{focusedDiagnostic.recommendation}</span>
                </div>
                {focusedDiagnostic.gapToMastery > 0 && (
                  <span className="font-mono tabular-nums text-red-700 shrink-0">
                    Gap to {params.weakThreshold}% mastery: −{focusedDiagnostic.gapToMastery.toFixed(1)} pts
                  </span>
                )}
              </div>
            )}
          </section>

          {/* Feature Impact Attribution & Nearest Cohort Neighbors */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <section className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Feature Contribution Breakdown
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Points added or subtracted from cohort baseline ({suite.cohortOverallAverage.toFixed(1)}%)
                </p>
              </div>
              <FeatureContributionChart contributions={prediction.featureContributions} maxItems={8} />
            </section>

            <section className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Nearest Cohort Peers
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Closest historical students in standardized feature space
                </p>
              </div>
              <div className="divide-y divide-slate-100">
                {prediction.nearestNeighbors.map(({ student, distance }) => (
                  <button
                    key={student.id}
                    type="button"
                    onClick={() => onSelectStudentFromCohort(student)}
                    className="w-full py-2.5 first:pt-0 last:pb-0 flex items-center justify-between gap-3 text-left hover:bg-slate-50 rounded-md px-1.5 -mx-1.5 transition-colors cursor-pointer"
                  >
                    <div className="min-w-0">
                      <div className="text-xs font-medium text-slate-900 truncate">
                        {student.name}
                      </div>
                      <div className="text-[11px] font-mono text-slate-500">
                        {student.id} · d = {distance.toFixed(2)}
                      </div>
                    </div>
                    <div className="text-right shrink-0">
                      <div className="text-xs font-mono tabular-nums font-semibold text-slate-900">
                        {student.actualFinalScore.toFixed(1)}%
                      </div>
                      <TierLabel tier={student.actualTier} className="text-[11px]" />
                    </div>
                  </button>
                ))}
              </div>
            </section>
          </div>
        </div>
      </div>
    </div>
  );
}
