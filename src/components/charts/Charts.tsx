import React, { useState } from 'react';
import {
  DecisionBoundaryCell,
  FeatureContribution,
  PerformanceTier,
  RegressionPoint,
  SubjectDiagnostic,
  TIER_ORDER,
} from '../../ml/types';
import { SEVERITY_STYLE, TIER_STYLE } from '../SemanticTier';

// 1. Subject Performance & Weak-Subject Mastery Bar Chart
export function SubjectDiagnosticChart({
  diagnostics,
  weakThreshold,
  selectedSubject,
  onSelectSubject,
}: {
  diagnostics: SubjectDiagnostic[];
  weakThreshold: number;
  selectedSubject: string | null;
  onSelectSubject?: (subject: string) => void;
}) {
  const width = 560;
  const rowH = 54;
  const topPad = 24;
  const leftPad = 128;
  const rightPad = 76;
  const bottomPad = 30;
  const chartW = width - leftPad - rightPad;
  const height = topPad + diagnostics.length * rowH + bottomPad;

  const xScale = (val: number) => leftPad + (Math.max(0, Math.min(100, val)) / 100) * chartW;
  const threshX = xScale(weakThreshold);

  return (
    <div className="w-full overflow-x-auto">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto min-w-[440px]"
        role="img"
        aria-label="Predicted subject scores compared to mastery threshold and cohort average"
      >
        {/* Vertical grid lines */}
        {[0, 25, 50, 75, 100].map((tick) => {
          const x = xScale(tick);
          return (
            <g key={tick}>
              <line
                x1={x}
                y1={topPad - 6}
                x2={x}
                y2={height - bottomPad}
                stroke="#e2e8f0"
                strokeWidth={1}
              />
              <text
                x={x}
                y={height - 10}
                textAnchor="middle"
                className="fill-slate-400 text-[10px] font-mono"
              >
                {tick}%
              </text>
            </g>
          );
        })}

        {/* Mastery threshold reference line */}
        <line
          x1={threshX}
          y1={topPad - 10}
          x2={threshX}
          y2={height - bottomPad}
          stroke="#b91c1c"
          strokeWidth={1.5}
          strokeDasharray="4 3"
        />
        <text
          x={threshX}
          y={12}
          textAnchor="middle"
          className="fill-red-700 text-[10px] font-mono font-medium"
        >
          Mastery {weakThreshold}%
        </text>

        {diagnostics.map((d, i) => {
          const y = topPad + i * rowH;
          const barW = Math.max(2, (d.predictedFinal / 100) * chartW);
          const cohortX = xScale(d.cohortAvg);
          const midtermX = xScale(d.midtermScore);
          const isSelected = selectedSubject === d.subject;
          const color = SEVERITY_STYLE[d.severity].bar;

          return (
            <g
              key={d.subject}
              className="cursor-pointer group"
              onClick={() => onSelectSubject?.(d.subject)}
            >
              {isSelected && (
                <rect
                  x={2}
                  y={y + 2}
                  width={width - 4}
                  height={rowH - 4}
                  rx={6}
                  fill="#eff6ff"
                  stroke="#bfdbfe"
                  strokeWidth={1}
                />
              )}

              {/* Subject Label & Code */}
              <text
                x={12}
                y={y + 23}
                className="fill-slate-900 text-[12px] font-medium"
              >
                {d.shortLabel}
              </text>
              <text
                x={12}
                y={y + 39}
                className="fill-slate-500 text-[10px] font-mono"
              >
                {d.code} · P(Weak) {Math.round(d.weakProbability * 100)}%
              </text>

              {/* Track */}
              <rect
                x={leftPad}
                y={y + 16}
                width={chartW}
                height={14}
                rx={3}
                fill="#f1f5f9"
              />

              {/* Predicted Final Score Bar */}
              <rect
                x={leftPad}
                y={y + 16}
                width={barW}
                height={14}
                rx={3}
                fill={color}
                opacity={0.88}
              />

              {/* Midterm marker (small hollow dot) */}
              <circle
                cx={midtermX}
                cy={y + 23}
                r={3.5}
                fill="#ffffff"
                stroke="#334155"
                strokeWidth={1.5}
              />

              {/* Cohort Average vertical tick */}
              <line
                x1={cohortX}
                y1={y + 11}
                x2={cohortX}
                y2={y + 35}
                stroke="#0f172a"
                strokeWidth={1.5}
              />

              {/* Score Value on Right */}
              <text
                x={width - 10}
                y={y + 27}
                textAnchor="end"
                className="fill-slate-900 text-[12px] font-mono font-semibold"
              >
                {d.predictedFinal.toFixed(1)}%
              </text>
            </g>
          );
        })}
      </svg>

      <div className="mt-2 flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-slate-500">
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block w-3 h-2 rounded-xs bg-slate-700" />
          Predicted Final
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block w-2 h-2 rounded-full border border-slate-700 bg-white" />
          Current Midterm
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block w-0.5 h-3 bg-slate-900" />
          Cohort Average
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block w-3 border-t border-dashed border-red-700" />
          Weakness Cutoff ({weakThreshold}%)
        </span>
      </div>
    </div>
  );
}

// 2. Diverging Linear Feature Attribution Chart (SHAP-like per-student contribution)
export function FeatureContributionChart({
  contributions,
  maxItems = 8,
}: {
  contributions: FeatureContribution[];
  maxItems?: number;
}) {
  const items = contributions.slice(0, maxItems);
  const maxAbs = Math.max(3, ...items.map((c) => Math.abs(c.contribution)));

  return (
    <div className="space-y-2.5">
      {items.map((item) => {
        const pct = Math.min(100, (Math.abs(item.contribution) / maxAbs) * 100);
        const isPos = item.contribution >= 0;
        return (
          <div key={item.key} className="grid grid-cols-[148px_1fr_58px] items-center gap-3 text-xs">
            <div className="truncate text-slate-700" title={`${item.label}: ${item.rawValue} ${item.unit}`}>
              <span className="font-medium text-slate-800">{item.label}</span>
              <span className="ml-1.5 font-mono text-[11px] text-slate-400">
                {item.rawValue}
              </span>
            </div>

            <div className="relative h-5 flex items-center">
              {/* Center axis */}
              <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-300" />
              <div className="w-1/2 flex justify-end pr-0.5">
                {!isPos && (
                  <div
                    className="h-3 rounded-l-xs bg-red-600/85"
                    style={{ width: `${pct}%` }}
                  />
                )}
              </div>
              <div className="w-1/2 flex justify-start pl-0.5">
                {isPos && (
                  <div
                    className="h-3 rounded-r-xs bg-blue-700/85"
                    style={{ width: `${pct}%` }}
                  />
                )}
              </div>
            </div>

            <div
              className={`text-right font-mono tabular-nums font-medium ${
                isPos ? 'text-blue-700' : 'text-red-700'
              }`}
            >
              {isPos ? '+' : ''}
              {item.contribution.toFixed(1)}
            </div>
          </div>
        );
      })}
    </div>
  );
}

// 3. Regression Actual vs. Predicted Scatter Plot
export function ActualVsPredictedPlot({
  points,
  rmse,
}: {
  points: RegressionPoint[];
  rmse: number;
}) {
  const [hovered, setHovered] = useState<RegressionPoint | null>(null);
  const width = 480;
  const height = 340;
  const pad = { top: 20, right: 24, bottom: 44, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const minV = 30;
  const maxV = 100;
  const xScale = (v: number) => pad.left + ((Math.max(minV, Math.min(maxV, v)) - minV) / (maxV - minV)) * plotW;
  const yScale = (v: number) => pad.top + plotH - ((Math.max(minV, Math.min(maxV, v)) - minV) / (maxV - minV)) * plotH;

  // ±RMSE confidence corridor polygon along y = x
  const bandPoints = [
    `${xScale(minV)},${yScale(Math.min(maxV, minV + rmse))}`,
    `${xScale(maxV - rmse)},${yScale(maxV)}`,
    `${xScale(maxV)},${yScale(maxV)}`,
    `${xScale(maxV)},${yScale(maxV - rmse)}`,
    `${xScale(minV + rmse)},${yScale(minV)}`,
    `${xScale(minV)},${yScale(minV)}`,
  ].join(' ');

  return (
    <div className="relative">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto"
        role="img"
        aria-label="Actual versus Predicted Final Scores scatter plot"
      >
        {/* Grid */}
        {[40, 55, 70, 85, 100].map((t) => (
          <g key={t}>
            <line
              x1={pad.left}
              y1={yScale(t)}
              x2={width - pad.right}
              y2={yScale(t)}
              stroke="#e2e8f0"
              strokeWidth={1}
            />
            <line
              x1={xScale(t)}
              y1={pad.top}
              x2={xScale(t)}
              y2={height - pad.bottom}
              stroke="#e2e8f0"
              strokeWidth={1}
            />
            <text
              x={pad.left - 8}
              y={yScale(t) + 3}
              textAnchor="end"
              className="fill-slate-400 text-[10px] font-mono"
            >
              {t}
            </text>
            <text
              x={xScale(t)}
              y={height - pad.bottom + 16}
              textAnchor="middle"
              className="fill-slate-400 text-[10px] font-mono"
            >
              {t}
            </text>
          </g>
        ))}

        {/* ±1 RMSE band */}
        <polygon points={bandPoints} fill="#dbeafe" opacity={0.45} />

        {/* Perfect prediction identity line y = x */}
        <line
          x1={xScale(minV)}
          y1={yScale(minV)}
          x2={xScale(maxV)}
          y2={yScale(maxV)}
          stroke="#1d4ed8"
          strokeWidth={1.5}
          strokeDasharray="5 4"
        />

        {/* Data points */}
        {points.map((pt) => {
          const isHov = hovered?.studentId === pt.studentId;
          return (
            <circle
              key={pt.studentId}
              cx={xScale(pt.actual)}
              cy={yScale(pt.predicted)}
              r={isHov ? 6 : 4}
              fill={Math.abs(pt.residual) > rmse * 1.5 ? '#b91c1c' : '#1d4ed8'}
              fillOpacity={isHov ? 1 : 0.78}
              stroke="#ffffff"
              strokeWidth={1.2}
              className="cursor-pointer transition-opacity"
              onMouseEnter={() => setHovered(pt)}
              onMouseLeave={() => setHovered(null)}
            />
          );
        })}

        {/* Axis Titles */}
        <text
          x={pad.left + plotW / 2}
          y={height - 8}
          textAnchor="middle"
          className="fill-slate-600 text-[11px] font-medium"
        >
          Actual Final Score (%)
        </text>
        <text
          x={14}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
          className="fill-slate-600 text-[11px] font-medium"
        >
          Predicted Score (%)
        </text>
      </svg>

      {hovered ? (
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2 text-xs text-slate-600 font-mono tabular-nums">
          <span className="font-sans font-medium text-slate-900">
            {hovered.studentName} ({hovered.studentId})
          </span>
          <span>
            Actual {hovered.actual}% · Pred {hovered.predicted}% · Err{' '}
            <span className={hovered.residual >= 0 ? 'text-blue-700' : 'text-red-700'}>
              {hovered.residual > 0 ? '+' : ''}
              {hovered.residual}
            </span>
          </span>
        </div>
      ) : (
        <div className="mt-2 flex items-center justify-between border-t border-slate-100 pt-2 text-xs text-slate-500">
          <span>Shaded corridor shows ±1 RMSE ({rmse.toFixed(2)} pts) around y = x</span>
          <span>Hover point to inspect</span>
        </div>
      )}
    </div>
  );
}

// 4. Regression Residual Distribution Plot
export function ResidualPlot({ points }: { points: RegressionPoint[] }) {
  const width = 480;
  const height = 240;
  const pad = { top: 18, right: 20, bottom: 38, left: 44 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxRes = Math.max(8, ...points.map((p) => Math.abs(p.residual)));
  const yLimit = Math.ceil(maxRes / 2) * 2;
  const xScale = (v: number) => pad.left + ((Math.max(30, Math.min(100, v)) - 30) / 70) * plotW;
  const yScale = (r: number) => pad.top + ((yLimit - r) / (2 * yLimit)) * plotH;

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full h-auto"
      role="img"
      aria-label="Residual errors across predicted score range"
    >
      {[-yLimit, -yLimit / 2, 0, yLimit / 2, yLimit].map((tick) => (
        <g key={tick}>
          <line
            x1={pad.left}
            y1={yScale(tick)}
            x2={width - pad.right}
            y2={yScale(tick)}
            stroke={tick === 0 ? '#64748b' : '#e2e8f0'}
            strokeWidth={tick === 0 ? 1.2 : 1}
            strokeDasharray={tick === 0 ? '4 3' : undefined}
          />
          <text
            x={pad.left - 8}
            y={yScale(tick) + 3}
            textAnchor="end"
            className="fill-slate-400 text-[10px] font-mono"
          >
            {tick > 0 ? `+${tick}` : tick}
          </text>
        </g>
      ))}

      {points.map((p) => (
        <g key={p.studentId}>
          <line
            x1={xScale(p.predicted)}
            y1={yScale(0)}
            x2={xScale(p.predicted)}
            y2={yScale(p.residual)}
            stroke={p.residual >= 0 ? '#93c5fd' : '#fca5a5'}
            strokeWidth={1.2}
          />
          <circle
            cx={xScale(p.predicted)}
            cy={yScale(p.residual)}
            r={3.5}
            fill={p.residual >= 0 ? '#1d4ed8' : '#b91c1c'}
          />
        </g>
      ))}

      <text
        x={pad.left + plotW / 2}
        y={height - 8}
        textAnchor="middle"
        className="fill-slate-600 text-[11px] font-medium"
      >
        Predicted Final Score (%)
      </text>
      <text
        x={12}
        y={pad.top + plotH / 2}
        textAnchor="middle"
        transform={`rotate(-90 12 ${pad.top + plotH / 2})`}
        className="fill-slate-600 text-[11px] font-medium"
      >
        Residual (pts)
      </text>
    </svg>
  );
}

// 5. Training Convergence Loss Curve (MSE or Cross-Entropy)
export function LossCurveChart({
  data,
  yLabel,
  color = '#1d4ed8',
}: {
  data: { epoch: number; value: number }[];
  yLabel: string;
  color?: string;
}) {
  if (data.length < 2) return null;
  const width = 460;
  const height = 210;
  const pad = { top: 18, right: 20, bottom: 36, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxE = data[data.length - 1].epoch;
  const minVal = Math.min(...data.map((d) => d.value));
  const maxVal = Math.max(...data.map((d) => d.value));
  const range = Math.max(0.05, maxVal - minVal);

  const xScale = (e: number) => pad.left + (e / Math.max(1, maxE)) * plotW;
  const yScale = (v: number) => pad.top + plotH - ((v - minVal) / range) * plotH;

  const pathD = data
    .map((d, i) => `${i === 0 ? 'M' : 'L'} ${xScale(d.epoch).toFixed(1)} ${yScale(d.value).toFixed(1)}`)
    .join(' ');

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto" role="img" aria-label={`${yLabel} over training epochs`}>
      {[0, 0.5, 1].map((f) => {
        const val = minVal + f * range;
        const y = yScale(val);
        return (
          <g key={f}>
            <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#e2e8f0" strokeWidth={1} />
            <text x={pad.left - 8} y={y + 3} textAnchor="end" className="fill-slate-400 text-[10px] font-mono">
              {val.toFixed(val > 10 ? 0 : 2)}
            </text>
          </g>
        );
      })}

      <path d={pathD} fill="none" stroke={color} strokeWidth={2} strokeLinejoin="round" />

      <text x={pad.left + plotW / 2} y={height - 6} textAnchor="middle" className="fill-slate-600 text-[11px] font-medium">
        Training Epoch (1 – {maxE})
      </text>
      <text
        x={12}
        y={pad.top + plotH / 2}
        textAnchor="middle"
        transform={`rotate(-90 12 ${pad.top + plotH / 2})`}
        className="fill-slate-600 text-[11px] font-medium"
      >
        {yLabel}
      </text>
    </svg>
  );
}

// 6. 2D Classification Decision Boundary Projection
export function DecisionBoundaryPlot({
  cells,
  points,
  activeStudentMarker,
}: {
  cells: DecisionBoundaryCell[];
  points: {
    id: string;
    name: string;
    xVal: number;
    yVal: number;
    actualTier: PerformanceTier;
    predictedTier: PerformanceTier;
  }[];
  activeStudentMarker?: { xVal: number; yVal: number };
}) {
  const [hovered, setHovered] = useState<(typeof points)[number] | null>(null);
  const width = 480;
  const height = 330;
  const pad = { top: 18, right: 20, bottom: 44, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xScale = (v: number) => pad.left + ((Math.max(35, Math.min(98, v)) - 35) / 63) * plotW;
  const yScale = (v: number) => pad.top + plotH - ((Math.max(45, Math.min(100, v)) - 45) / 55) * plotH;

  const cellW = plotW / 21 + 1;
  const cellH = plotH / 15 + 1;

  const renderShape = (tier: PerformanceTier, cx: number, cy: number, size: number) => {
    const fill = TIER_STYLE[tier].fill;
    if (tier === 'Distinction') {
      return <circle cx={cx} cy={cy} r={size} fill={fill} stroke="#ffffff" strokeWidth={1.2} />;
    }
    if (tier === 'Proficient') {
      return (
        <polygon
          points={`${cx},${cy - size - 1} ${cx + size + 1},${cy} ${cx},${cy + size + 1} ${cx - size - 1},${cy}`}
          fill={fill}
          stroke="#ffffff"
          strokeWidth={1.2}
        />
      );
    }
    if (tier === 'Developing') {
      return (
        <polygon
          points={`${cx},${cy - size - 1} ${cx + size + 1},${cy + size} ${cx - size - 1},${cy + size}`}
          fill={fill}
          stroke="#ffffff"
          strokeWidth={1.2}
        />
      );
    }
    return (
      <rect
        x={cx - size}
        y={cy - size}
        width={size * 2}
        height={size * 2}
        fill={fill}
        stroke="#ffffff"
        strokeWidth={1.2}
      />
    );
  };

  return (
    <div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto"
        role="img"
        aria-label="2D classification decision boundary over Midterm Average and Attendance Rate"
      >
        <defs>
          <clipPath id="boundary-clip">
            <rect x={pad.left} y={pad.top} width={plotW} height={plotH} />
          </clipPath>
        </defs>

        {/* Decision region shading */}
        <g clipPath="url(#boundary-clip)">
          {cells.map((cell, idx) => (
            <rect
              key={idx}
              x={xScale(cell.xVal) - cellW / 2}
              y={yScale(cell.yVal) - cellH / 2}
              width={cellW}
              height={cellH}
              fill={TIER_STYLE[cell.tier].lightFill}
              opacity={0.75}
            />
          ))}
        </g>

        {/* Border frame */}
        <rect
          x={pad.left}
          y={pad.top}
          width={plotW}
          height={plotH}
          fill="none"
          stroke="#cbd5e1"
          strokeWidth={1}
        />

        {/* Ticks */}
        {[40, 55, 70, 85, 95].map((xTick) => (
          <text
            key={xTick}
            x={xScale(xTick)}
            y={height - pad.bottom + 16}
            textAnchor="middle"
            className="fill-slate-400 text-[10px] font-mono"
          >
            {xTick}%
          </text>
        ))}
        {[50, 65, 80, 95].map((yTick) => (
          <text
            key={yTick}
            x={pad.left - 8}
            y={yScale(yTick) + 3}
            textAnchor="end"
            className="fill-slate-400 text-[10px] font-mono"
          >
            {yTick}%
          </text>
        ))}

        {/* Held-out test points */}
        {points.map((pt) => (
          <g
            key={pt.id}
            className="cursor-pointer"
            onMouseEnter={() => setHovered(pt)}
            onMouseLeave={() => setHovered(null)}
          >
            {renderShape(
              pt.actualTier,
              xScale(pt.xVal),
              yScale(pt.yVal),
              hovered?.id === pt.id ? 6 : 4.2
            )}
          </g>
        ))}

        {/* Current student crosshair */}
        {activeStudentMarker && (
          <g>
            <circle
              cx={xScale(activeStudentMarker.xVal)}
              cy={yScale(activeStudentMarker.yVal)}
              r={8}
              fill="none"
              stroke="#0f172a"
              strokeWidth={2}
            />
            <circle
              cx={xScale(activeStudentMarker.xVal)}
              cy={yScale(activeStudentMarker.yVal)}
              r={2.5}
              fill="#0f172a"
            />
          </g>
        )}

        <text
          x={pad.left + plotW / 2}
          y={height - 8}
          textAnchor="middle"
          className="fill-slate-600 text-[11px] font-medium"
        >
          Weighted Midterm Average (%)
        </text>
        <text
          x={14}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
          className="fill-slate-600 text-[11px] font-medium"
        >
          Attendance Rate (%)
        </text>
      </svg>

      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          {TIER_ORDER.map((t) => (
            <span key={t} className={`inline-flex items-center gap-1 font-medium ${TIER_STYLE[t].text}`}>
              <span className="text-[10px]">{TIER_STYLE[t].symbol}</span>
              <span>{t}</span>
            </span>
          ))}
        </div>
        {hovered && (
          <span className="font-mono text-slate-600">
            {hovered.name}: Actual {hovered.actualTier} · Pred {hovered.predictedTier}
          </span>
        )}
      </div>
    </div>
  );
}
