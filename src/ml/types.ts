export type SubjectKey = 'math' | 'physics' | 'cs' | 'chemistry' | 'english';

export type PerformanceTier = 'Distinction' | 'Proficient' | 'Developing' | 'At-Risk';

export const SUBJECT_KEYS: SubjectKey[] = [
  'math',
  'physics',
  'cs',
  'chemistry',
  'english',
];

export const SUBJECT_META: Record<
  SubjectKey,
  { label: string; shortLabel: string; code: string; creditWeight: number }
> = {
  math: { label: 'Mathematics', shortLabel: 'Math', code: 'MTH-201', creditWeight: 0.24 },
  physics: { label: 'Physics', shortLabel: 'Physics', code: 'PHY-204', creditWeight: 0.2 },
  cs: { label: 'Computer Science', shortLabel: 'Comp Sci', code: 'CSC-210', creditWeight: 0.22 },
  chemistry: { label: 'Chemistry', shortLabel: 'Chem', code: 'CHM-108', creditWeight: 0.17 },
  english: { label: 'English & Literature', shortLabel: 'English', code: 'ENG-115', creditWeight: 0.17 },
};

export const TIER_ORDER: PerformanceTier[] = [
  'Distinction',
  'Proficient',
  'Developing',
  'At-Risk',
];

export interface StudentFeatures {
  studyHoursPerWeek: number;
  attendanceRate: number;
  assignmentCompletion: number;
  previousGpa: number;
  sleepHours: number;
  practiceTestsTaken: number;
  subjectMidterms: Record<SubjectKey, number>;
  subjectStudyHours: Record<SubjectKey, number>;
}

export interface StudentRecord {
  id: string;
  name: string;
  cohort: string;
  features: StudentFeatures;
  actualFinalScore: number;
  actualSubjectFinals: Record<SubjectKey, number>;
  actualTier: PerformanceTier;
  isCustom?: boolean;
}

export interface ModelHyperparams {
  trainSplitRatio: number;
  ridgeLambda: number;
  learningRate: number;
  epochs: number;
  knnK: number;
  regressionAlgorithm: 'ridge' | 'gradient_descent';
  classificationAlgorithm: 'softmax' | 'knn';
  weakThreshold: number;
}

export const DEFAULT_HYPERPARAMS: ModelHyperparams = {
  trainSplitRatio: 0.8,
  ridgeLambda: 1.0,
  learningRate: 0.15,
  epochs: 220,
  knnK: 5,
  regressionAlgorithm: 'ridge',
  classificationAlgorithm: 'softmax',
  weakThreshold: 65,
};

export interface StandardScaler {
  means: number[];
  stds: number[];
}

export interface FeatureSpec {
  key: string;
  label: string;
  unit: string;
}

export interface RegressionPoint {
  studentId: string;
  studentName: string;
  actual: number;
  predicted: number;
  residual: number;
}

export interface TrainedRegressor {
  weights: number[]; // standardized weights (excluding bias)
  bias: number;
  scaler: StandardScaler;
  r2: number;
  mae: number;
  rmse: number;
  trainR2: number;
  testPoints: RegressionPoint[];
  lossHistory: { epoch: number; mse: number }[];
}

export interface ClassMetricRow {
  tier: PerformanceTier;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface TrainedClassifier {
  accuracy: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  confusionMatrix: number[][]; // rows = actual, cols = predicted
  classMetrics: ClassMetricRow[];
  lossHistory: { epoch: number; loss: number }[];
  // Softmax params (for softmax model)
  weights?: number[][]; // [numClasses][numFeatures]
  biases?: number[];
  scaler: StandardScaler;
}

export interface BinaryLogisticModel {
  weights: number[];
  bias: number;
  scaler: StandardScaler;
  accuracy: number;
  positiveRate: number;
}

export interface DecisionBoundaryCell {
  xVal: number; // midterm average (35..98)
  yVal: number; // attendance rate (45..100)
  tier: PerformanceTier;
  confidence: number;
}

export interface TrainedMLSuite {
  trainCount: number;
  testCount: number;
  featureSpecs: FeatureSpec[];
  ridgeRegressor: TrainedRegressor;
  gdRegressor: TrainedRegressor;
  subjectRegressors: Record<SubjectKey, TrainedRegressor>;
  softmaxClassifier: TrainedClassifier;
  knnClassifier: TrainedClassifier;
  weakSubjectClassifiers: Record<SubjectKey, BinaryLogisticModel>;
  cohortSubjectAverages: Record<SubjectKey, number>;
  cohortOverallAverage: number;
  decisionBoundary: DecisionBoundaryCell[];
  boundaryPoints: {
    id: string;
    name: string;
    xVal: number;
    yVal: number;
    actualTier: PerformanceTier;
    predictedTier: PerformanceTier;
  }[];
  trainedAtMs: number;
}

export interface FeatureContribution {
  key: string;
  label: string;
  rawValue: number;
  unit: string;
  weight: number;
  contribution: number;
}

export interface SubjectDiagnostic {
  subject: SubjectKey;
  label: string;
  shortLabel: string;
  code: string;
  midtermScore: number;
  studyHours: number;
  predictedFinal: number;
  cohortAvg: number;
  deltaFromCohort: number;
  weakProbability: number;
  isWeak: boolean;
  severity: 'Critical' | 'Watch' | 'Nominal' | 'Strong';
  gapToMastery: number;
  primaryDriver: string;
  recommendation: string;
}

export interface StudentPrediction {
  predictedScore: number;
  predictedGpa: number;
  confidenceLow: number;
  confidenceHigh: number;
  predictedTier: PerformanceTier;
  tierProbabilities: Record<PerformanceTier, number>;
  featureContributions: FeatureContribution[];
  subjectDiagnostics: SubjectDiagnostic[];
  weakSubjects: SubjectDiagnostic[];
  nearestNeighbors: {
    student: StudentRecord;
    distance: number;
  }[];
}
