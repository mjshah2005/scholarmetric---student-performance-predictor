import { PerformanceTier, SubjectDiagnostic } from '../ml/types';

export const TIER_STYLE: Record<
  PerformanceTier,
  {
    text: string;
    fill: string;
    lightFill: string;
    symbol: string;
    description: string;
  }
> = {
  Distinction: {
    text: 'text-emerald-700',
    fill: '#15803d',
    lightFill: '#dcfce7',
    symbol: '●',
    description: '85 – 100 composite score',
  },
  Proficient: {
    text: 'text-blue-700',
    fill: '#1d4ed8',
    lightFill: '#dbeafe',
    symbol: '◆',
    description: '70 – 84.9 composite score',
  },
  Developing: {
    text: 'text-amber-700',
    fill: '#b45309',
    lightFill: '#fef3c7',
    symbol: '▲',
    description: '55 – 69.9 composite score',
  },
  'At-Risk': {
    text: 'text-red-700',
    fill: '#b91c1c',
    lightFill: '#fee2e2',
    symbol: '■',
    description: 'Below 55 composite score',
  },
};

export const SEVERITY_STYLE: Record<
  SubjectDiagnostic['severity'],
  { text: string; bar: string; symbol: string }
> = {
  Critical: { text: 'text-red-700', bar: '#b91c1c', symbol: '■' },
  Watch: { text: 'text-amber-700', bar: '#b45309', symbol: '▲' },
  Nominal: { text: 'text-blue-700', bar: '#1d4ed8', symbol: '◆' },
  Strong: { text: 'text-emerald-700', bar: '#15803d', symbol: '●' },
};

export function TierLabel({
  tier,
  className = '',
}: {
  tier: PerformanceTier;
  className?: string;
}) {
  const s = TIER_STYLE[tier];
  return (
    <span className={`inline-flex items-center gap-1.5 font-medium whitespace-nowrap ${s.text} ${className}`}>
      <span aria-hidden="true" className="text-[10px] leading-none">
        {s.symbol}
      </span>
      <span>{tier}</span>
    </span>
  );
}

export function SeverityLabel({
  severity,
  className = '',
}: {
  severity: SubjectDiagnostic['severity'];
  className?: string;
}) {
  const s = SEVERITY_STYLE[severity];
  return (
    <span className={`inline-flex items-center gap-1.5 font-medium whitespace-nowrap ${s.text} ${className}`}>
      <span aria-hidden="true" className="text-[10px] leading-none">
        {s.symbol}
      </span>
      <span>{severity}</span>
    </span>
  );
}
