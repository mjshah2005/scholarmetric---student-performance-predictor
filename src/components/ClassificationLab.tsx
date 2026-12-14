import React, { useState } from 'react';
import { getMidtermAverage } from '../ml/engine';
import {
  ModelHyperparams,
  SUBJECT_KEYS,
  SUBJECT_META,
  StudentFeatures,
  TIER_ORDER,
  TrainedMLSuite,
} from '../ml/types';
import { TierLabel } from './SemanticTier';
import { DecisionBoundaryPlot, LossCurveChart } from './charts/Charts';

interface ClassificationLabProps {
  suite: TrainedMLSuite;
  params: ModelHyperparams;
  activeFeatures: StudentFeatures;
  onUpdateParams: (patch: Partial<ModelHyperparams>) => void;
}

export function ClassificationLab({
  suite,
  params,
  activeFeatures,
  onUpdateParams,
}: ClassificationLabProps) {
  const [hoveredCell, setHoveredCell] = useState<{ row: number; col: number } | null>(null);

  const active =
    params.classificationAlgorithm === 'softmax'
      ? suite.softmaxClassifier
      : suite.knnClassifier;

  const maxCellCount = Math.max(
    1,
    ...active.confusionMatrix.flatMap((row) => row)
  );

  const activeMarker = {
    xVal: getMidtermAverage(activeFeatures),
    yVal: activeFeatures.attendanceRate,
  };

  return (
    <div className="space-y-6">
      {/* Header & Classifier Switch */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-slate-900">
            Classification Model Lab
          </h1>
          <p className="mt-0.5 text-sm text-slate-500">
            4-Tier performance classification & binary weak-subject detection · Held-out test{' '}
            <span className="font-mono text-slate-800">{suite.testCount}</span> students
          </p>
        </div>

        <div className="flex items-center gap-1 rounded-lg bg-slate-100 p-1">
          <button
            type="button"
            onClick={() => onUpdateParams({ classificationAlgorithm: 'softmax' })}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              params.classificationAlgorithm === 'softmax'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Softmax Logistic Regression
          </button>
          <button
            type="button"
            onClick={() => onUpdateParams({ classificationAlgorithm: 'knn' })}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              params.classificationAlgorithm === 'knn'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            k-Nearest Neighbors
          </button>
        </div>
      </div>

      {/* Classification Hyperparameters */}
      <section className="bg-white border border-slate-200 rounded-xl p-5">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6 items-end">
          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <label className="font-medium text-slate-700">k-NN Neighbor Count (k)</label>
              <span className="font-mono text-slate-900">k = {params.knnK}</span>
            </div>
            <div className="flex items-center gap-1 rounded-lg bg-slate-100 p-1">
              {[3, 5, 7, 9].map((kVal) => (
                <button
                  key={kVal}
                  type="button"
                  onClick={() => onUpdateParams({ knnK: kVal })}
                  className={`flex-1 py-1 text-xs font-mono rounded-md transition-colors cursor-pointer ${
                    params.knnK === kVal
                      ? 'bg-white text-slate-900 font-medium shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  k={kVal}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="flex justify-between text-xs">
              <label className="font-medium text-slate-700">Weak Subject Mastery Cutoff</label>
              <span className="font-mono tabular-nums text-slate-900">{params.weakThreshold}%</span>
            </div>
            <input
              type="range"
              min={55}
              max={75}
              step={1}
              value={params.weakThreshold}
              onChange={(e) => onUpdateParams({ weakThreshold: parseInt(e.target.value, 10) })}
              className="metric-slider w-full"
            />
          </div>

          <div className="space-y-1.5">
            <div className="flex justify-between text-xs">
              <label className="font-medium text-slate-700">L2 Regularization (λ)</label>
              <span className="font-mono tabular-nums text-slate-900">{params.ridgeLambda.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.05}
              max={12}
              step={0.05}
              value={params.ridgeLambda}
              onChange={(e) => onUpdateParams({ ridgeLambda: parseFloat(e.target.value) })}
              className="metric-slider w-full"
            />
          </div>
        </div>
      </section>

      {/* Classification Benchmark Strip */}
      <section className="bg-white border border-slate-200 rounded-xl p-5">
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-6 lg:divide-x lg:divide-slate-200">
          <div>
            <p className="text-xs font-medium text-slate-500">Test Accuracy</p>
            <p className="mt-1 text-2xl font-bold font-mono tabular-nums text-slate-900">
              {(active.accuracy * 100).toFixed(1)}%
            </p>
            <p className="mt-0.5 text-xs text-slate-500">
              Correct tier classification
            </p>
          </div>
          <div className="lg:pl-6">
            <p className="text-xs font-medium text-slate-500">Macro F1-Score</p>
            <p className="mt-1 text-2xl font-bold font-mono tabular-nums text-slate-900">
              {active.macroF1.toFixed(2)}
            </p>
            <p className="mt-0.5 text-xs text-slate-500">
              Balanced across 4 tiers
            </p>
          </div>
          <div className="lg:pl-6">
            <p className="text-xs font-medium text-slate-500">Macro Precision / Recall</p>
            <p className="mt-1 text-2xl font-bold font-mono tabular-nums text-slate-900">
              {active.macroPrecision.toFixed(2)}{' '}
              <span className="text-base font-normal text-slate-400">/</span>{' '}
              {active.macroRecall.toFixed(2)}
            </p>
            <p className="mt-0.5 text-xs text-slate-500">
              Test macro averages
            </p>
          </div>
          <div className="lg:pl-6">
            <p className="text-xs font-medium text-slate-500">Classifier Comparison</p>
            <div className="mt-1.5 space-y-1 text-xs font-mono tabular-nums">
              <div className="flex justify-between">
                <span className="font-sans text-slate-600">Softmax Logistic</span>
                <span className="font-semibold text-slate-900">
                  {(suite.softmaxClassifier.accuracy * 100).toFixed(1)}% · F1 {suite.softmaxClassifier.macroF1.toFixed(2)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="font-sans text-slate-600">{params.knnK}-NN Classifier</span>
                <span className="font-semibold text-slate-900">
                  {(suite.knnClassifier.accuracy * 100).toFixed(1)}% · F1 {suite.knnClassifier.macroF1.toFixed(2)}
                </span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Confusion Matrix & 2D Decision Boundary */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-6 bg-white border border-slate-200 rounded-xl p-5 flex flex-col justify-between space-y-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              4×4 Confusion Matrix
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Rows show actual student tier; columns show predicted tier on the held-out test set
            </p>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-xs">
              <thead>
                <tr>
                  <th className="p-2 text-left text-slate-400 font-normal">Actual \ Pred</th>
                  {TIER_ORDER.map((tier) => (
                    <th key={tier} className="p-2 text-center font-medium text-slate-700">
                      {tier}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {TIER_ORDER.map((actualTier, rIdx) => (
                  <tr key={actualTier}>
                    <td className="p-2 font-medium text-slate-700 whitespace-nowrap">
                      <TierLabel tier={actualTier} />
                    </td>
                    {TIER_ORDER.map((predTier, cIdx) => {
                      const count = active.confusionMatrix[rIdx][cIdx];
                      const isDiag = rIdx === cIdx;
                      const intensity = count / maxCellCount;
                      const bgStyle =
                        count === 0
                          ? '#f8fafc'
                          : isDiag
                          ? `rgba(29, 78, 216, ${0.14 + intensity * 0.72})`
                          : `rgba(185, 28, 28, ${0.12 + intensity * 0.45})`;
                      const textDark = isDiag ? intensity < 0.55 : true;

                      return (
                        <td
                          key={predTier}
                          onMouseEnter={() => setHoveredCell({ row: rIdx, col: cIdx })}
                          onMouseLeave={() => setHoveredCell(null)}
                          style={{ backgroundColor: bgStyle }}
                          className={`p-3 text-center font-mono tabular-nums text-sm font-semibold border border-white rounded-xs transition-transform ${
                            textDark ? 'text-slate-900' : 'text-white'
                          }`}
                        >
                          {count}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="border-t border-slate-100 pt-2.5 text-xs text-slate-600">
            {hoveredCell ? (
              <span>
                <span className="font-mono font-semibold text-slate-900">
                  {active.confusionMatrix[hoveredCell.row][hoveredCell.col]}
                </span>{' '}
                test students with actual tier{' '}
                <span className="font-medium text-slate-900">{TIER_ORDER[hoveredCell.row]}</span>{' '}
                were classified as{' '}
                <span className="font-medium text-slate-900">{TIER_ORDER[hoveredCell.col]}</span>.
              </span>
            ) : (
              <span className="text-slate-500">
                Blue diagonal cells represent correct classifications; crimson off-diagonal cells show tier misclassifications.
              </span>
            )}
          </div>
        </section>

        <section className="lg:col-span-6 bg-white border border-slate-200 rounded-xl p-5 space-y-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              2D Classification Decision Regions
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Midterm Average vs. Attendance Rate · Ring crosshair marks current student from Predictor
            </p>
          </div>
          <DecisionBoundaryPlot
            cells={suite.decisionBoundary}
            points={suite.boundaryPoints}
            activeStudentMarker={activeMarker}
          />
        </section>
      </div>

      {/* Per-Class Metrics, Binary Weak-Subject Classifiers & Cross-Entropy Curve */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-4 bg-white border border-slate-200 rounded-xl p-5 space-y-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Per-Tier Classification Report</h2>
            <p className="text-xs text-slate-500 mt-0.5">Precision, Recall, F1, and test support</p>
          </div>
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-2 font-medium">Tier</th>
                <th className="py-2 px-1.5 font-medium text-right">Prec</th>
                <th className="py-2 px-1.5 font-medium text-right">Rec</th>
                <th className="py-2 px-1.5 font-medium text-right">F1</th>
                <th className="py-2 pl-1.5 font-medium text-right">n</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {active.classMetrics.map((m) => (
                <tr key={m.tier}>
                  <td className="py-2.5 pr-2">
                    <TierLabel tier={m.tier} />
                  </td>
                  <td className="py-2.5 px-1.5 text-right font-mono tabular-nums text-slate-700">
                    {m.precision.toFixed(2)}
                  </td>
                  <td className="py-2.5 px-1.5 text-right font-mono tabular-nums text-slate-700">
                    {m.recall.toFixed(2)}
                  </td>
                  <td className="py-2.5 px-1.5 text-right font-mono tabular-nums font-semibold text-slate-900">
                    {m.f1.toFixed(2)}
                  </td>
                  <td className="py-2.5 pl-1.5 text-right font-mono tabular-nums text-slate-500">
                    {m.support}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>

        <section className="lg:col-span-4 bg-white border border-slate-200 rounded-xl p-5 space-y-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Weak-Subject Binary Classifiers
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Logistic classifiers flagging final score &lt;{params.weakThreshold}%
            </p>
          </div>
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-2 font-medium">Subject</th>
                <th className="py-2 px-2 font-medium text-right">Test Acc</th>
                <th className="py-2 pl-2 font-medium text-right">Weak Rate</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {SUBJECT_KEYS.map((subject) => {
                const bin = suite.weakSubjectClassifiers[subject];
                return (
                  <tr key={subject}>
                    <td className="py-2.5 pr-2 font-medium text-slate-900">
                      {SUBJECT_META[subject].label}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums font-semibold text-slate-900">
                      {(bin.accuracy * 100).toFixed(0)}%
                    </td>
                    <td className="py-2.5 pl-2 text-right font-mono tabular-nums text-slate-600">
                      {(bin.positiveRate * 100).toFixed(0)}%
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </section>

        <section className="lg:col-span-4 bg-white border border-slate-200 rounded-xl p-5 space-y-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Softmax Cross-Entropy Loss
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Multinomial logistic convergence over {params.epochs} epochs
            </p>
          </div>
          <LossCurveChart
            data={suite.softmaxClassifier.lossHistory.map((h) => ({
              epoch: h.epoch,
              value: h.loss,
            }))}
            yLabel="Cross-Entropy"
            color="#0f766e"
          />
        </section>
      </div>
    </div>
  );
}
