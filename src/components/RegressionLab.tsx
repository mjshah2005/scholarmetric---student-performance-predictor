import React from 'react';
import {
  ModelHyperparams,
  SUBJECT_KEYS,
  SUBJECT_META,
  TrainedMLSuite,
} from '../ml/types';
import {
  ActualVsPredictedPlot,
  LossCurveChart,
  ResidualPlot,
} from './charts/Charts';

interface RegressionLabProps {
  suite: TrainedMLSuite;
  params: ModelHyperparams;
  onUpdateParams: (patch: Partial<ModelHyperparams>) => void;
}

export function RegressionLab({
  suite,
  params,
  onUpdateParams,
}: RegressionLabProps) {
  const active =
    params.regressionAlgorithm === 'ridge'
      ? suite.ridgeRegressor
      : suite.gdRegressor;

  const weightRows = suite.featureSpecs
    .map((spec, idx) => ({
      ...spec,
      weight: active.weights[idx] ?? 0,
    }))
    .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));

  const maxAbsWeight = Math.max(1, ...weightRows.map((w) => Math.abs(w.weight)));

  return (
    <div className="space-y-6">
      {/* Header & Algorithm Switch */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-slate-900">
            Regression Model Analysis
          </h1>
          <p className="mt-0.5 text-sm text-slate-500">
            Continuous final exam score prediction (0–100%) · Trained on{' '}
            <span className="font-mono text-slate-800">{suite.trainCount}</span> students · Held-out test{' '}
            <span className="font-mono text-slate-800">{suite.testCount}</span> students
          </p>
        </div>

        <div className="flex items-center gap-1 rounded-lg bg-slate-100 p-1">
          <button
            type="button"
            onClick={() => onUpdateParams({ regressionAlgorithm: 'ridge' })}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              params.regressionAlgorithm === 'ridge'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Ridge Linear Regression
          </button>
          <button
            type="button"
            onClick={() => onUpdateParams({ regressionAlgorithm: 'gradient_descent' })}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              params.regressionAlgorithm === 'gradient_descent'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Batch Gradient Descent
          </button>
        </div>
      </div>

      {/* Hyperparameter Controls Bar */}
      <section className="bg-white border border-slate-200 rounded-xl p-5">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-5 items-end">
          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <label className="font-medium text-slate-700">Train / Test Split</label>
              <span className="font-mono text-slate-900">
                {Math.round(params.trainSplitRatio * 100)} / {Math.round((1 - params.trainSplitRatio) * 100)}
              </span>
            </div>
            <div className="flex items-center gap-1 rounded-lg bg-slate-100 p-1">
              {[0.7, 0.8, 0.85].map((ratio) => (
                <button
                  key={ratio}
                  type="button"
                  onClick={() => onUpdateParams({ trainSplitRatio: ratio })}
                  className={`flex-1 py-1 text-xs font-mono rounded-md transition-colors cursor-pointer ${
                    params.trainSplitRatio === ratio
                      ? 'bg-white text-slate-900 font-medium shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {Math.round(ratio * 100)}%
                </button>
              ))}
            </div>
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

          <div className="space-y-1.5">
            <div className="flex justify-between text-xs">
              <label className="font-medium text-slate-700">GD Learning Rate (α)</label>
              <span className="font-mono tabular-nums text-slate-900">{params.learningRate.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.02}
              max={0.35}
              step={0.01}
              value={params.learningRate}
              onChange={(e) => onUpdateParams({ learningRate: parseFloat(e.target.value) })}
              className="metric-slider w-full"
            />
          </div>

          <div className="space-y-1.5">
            <div className="flex justify-between text-xs">
              <label className="font-medium text-slate-700">Training Epochs</label>
              <span className="font-mono tabular-nums text-slate-900">{params.epochs}</span>
            </div>
            <input
              type="range"
              min={60}
              max={400}
              step={20}
              value={params.epochs}
              onChange={(e) => onUpdateParams({ epochs: parseInt(e.target.value, 10) })}
              className="metric-slider w-full"
            />
          </div>
        </div>
      </section>

      {/* Primary KPI Benchmark Row */}
      <section className="bg-white border border-slate-200 rounded-xl p-5">
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-6 lg:divide-x lg:divide-slate-200">
          <div>
            <p className="text-xs font-medium text-slate-500">Test R² (Variance Explained)</p>
            <p className="mt-1 text-2xl font-bold font-mono tabular-nums text-slate-900">
              {active.r2.toFixed(2)}
            </p>
            <p className="mt-0.5 text-xs font-mono text-slate-500">
              Train R² {active.trainR2.toFixed(2)}
            </p>
          </div>
          <div className="lg:pl-6">
            <p className="text-xs font-medium text-slate-500">Root Mean Squared Error</p>
            <p className="mt-1 text-2xl font-bold font-mono tabular-nums text-slate-900">
              {active.rmse.toFixed(2)} <span className="text-sm font-normal text-slate-500">pts</span>
            </p>
            <p className="mt-0.5 text-xs text-slate-500">
              Held-out test standard error
            </p>
          </div>
          <div className="lg:pl-6">
            <p className="text-xs font-medium text-slate-500">Mean Absolute Error</p>
            <p className="mt-1 text-2xl font-bold font-mono tabular-nums text-slate-900">
              {active.mae.toFixed(2)} <span className="text-sm font-normal text-slate-500">pts</span>
            </p>
            <p className="mt-0.5 text-xs text-slate-500">
              Avg prediction deviation
            </p>
          </div>
          <div className="lg:pl-6">
            <p className="text-xs font-medium text-slate-500">Model Comparison (Test R²)</p>
            <div className="mt-1.5 space-y-1 text-xs font-mono tabular-nums">
              <div className="flex justify-between">
                <span className="font-sans text-slate-600">Ridge Closed-Form</span>
                <span className="font-semibold text-slate-900">
                  {suite.ridgeRegressor.r2.toFixed(2)} · RMSE {suite.ridgeRegressor.rmse.toFixed(1)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="font-sans text-slate-600">Gradient Descent</span>
                <span className="font-semibold text-slate-900">
                  {suite.gdRegressor.r2.toFixed(2)} · RMSE {suite.gdRegressor.rmse.toFixed(1)}
                </span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Diagnostic Scatter & Residuals */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-6 bg-white border border-slate-200 rounded-xl p-5 space-y-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Actual vs. Predicted Final Scores
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Held-out test cohort ({suite.testCount} students) · Dashed diagonal indicates perfect fit
            </p>
          </div>
          <ActualVsPredictedPlot points={active.testPoints} rmse={active.rmse} />
        </section>

        <div className="lg:col-span-6 space-y-6">
          <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Test Residual Distribution
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Prediction error (Actual − Predicted) across score range
              </p>
            </div>
            <ResidualPlot points={active.testPoints} />
          </section>

          <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Gradient Descent MSE Convergence
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Training Mean Squared Error across {params.epochs} epochs (α = {params.learningRate.toFixed(2)})
              </p>
            </div>
            <LossCurveChart
              data={suite.gdRegressor.lossHistory.map((h) => ({ epoch: h.epoch, value: h.mse }))}
              yLabel="Training MSE"
            />
          </section>
        </div>
      </div>

      {/* Standardized Feature Weights & Subject-Level Regressor Table */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-6 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Standardized Feature Coefficients (β)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Score points gained per +1 standard deviation increase in each input feature
            </p>
          </div>

          <div className="space-y-2.5">
            {weightRows.map((row) => {
              const pct = Math.min(100, (Math.abs(row.weight) / maxAbsWeight) * 100);
              const isPos = row.weight >= 0;
              return (
                <div
                  key={row.key}
                  className="grid grid-cols-[156px_1fr_64px] items-center gap-3 text-xs"
                >
                  <span className="font-medium text-slate-800 truncate">{row.label}</span>
                  <div className="h-2.5 bg-slate-100 rounded-xs overflow-hidden">
                    <div
                      className={`h-full rounded-xs ${isPos ? 'bg-blue-700' : 'bg-red-600'}`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <span
                    className={`text-right font-mono tabular-nums font-medium ${
                      isPos ? 'text-blue-700' : 'text-red-700'
                    }`}
                  >
                    {isPos ? '+' : ''}
                    {row.weight.toFixed(2)}
                  </span>
                </div>
              );
            })}
          </div>
        </section>

        <section className="lg:col-span-6 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Per-Subject Regression Models
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Dedicated course regressors used to forecast subject finals and detect weak subjects
            </p>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-3 font-medium">Course</th>
                  <th className="py-2 px-2 font-medium text-right">Cohort Avg</th>
                  <th className="py-2 px-2 font-medium text-right">Test R²</th>
                  <th className="py-2 px-2 font-medium text-right">RMSE</th>
                  <th className="py-2 pl-2 font-medium text-right">MAE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {SUBJECT_KEYS.map((subject) => {
                  const reg = suite.subjectRegressors[subject];
                  const meta = SUBJECT_META[subject];
                  return (
                    <tr key={subject} className="hover:bg-slate-50">
                      <td className="py-2.5 pr-3">
                        <span className="font-medium text-slate-900">{meta.label}</span>
                        <span className="ml-2 font-mono text-slate-400">{meta.code}</span>
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums text-slate-700">
                        {suite.cohortSubjectAverages[subject].toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums font-semibold text-slate-900">
                        {reg.r2.toFixed(2)}
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums text-slate-700">
                        {reg.rmse.toFixed(2)}
                      </td>
                      <td className="py-2.5 pl-2 text-right font-mono tabular-nums text-slate-700">
                        {reg.mae.toFixed(2)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
}
