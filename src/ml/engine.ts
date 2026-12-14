import { clamp, round1, round2, scoreToGpa, scoreToTier } from './dataset';
import {
  BinaryLogisticModel,
  ClassMetricRow,
  DecisionBoundaryCell,
  FeatureContribution,
  FeatureSpec,
  ModelHyperparams,
  PerformanceTier,
  RegressionPoint,
  SUBJECT_KEYS,
  SUBJECT_META,
  StandardScaler,
  StudentFeatures,
  StudentPrediction,
  StudentRecord,
  SubjectDiagnostic,
  SubjectKey,
  TIER_ORDER,
  TrainedClassifier,
  TrainedMLSuite,
  TrainedRegressor,
} from './types';

export const GLOBAL_FEATURE_SPECS: FeatureSpec[] = [
  { key: 'studyHoursPerWeek', label: 'Weekly Study Hours', unit: 'hrs/wk' },
  { key: 'attendanceRate', label: 'Attendance Rate', unit: '%' },
  { key: 'assignmentCompletion', label: 'Assignment Completion', unit: '%' },
  { key: 'previousGpa', label: 'Previous GPA', unit: 'GPA' },
  { key: 'sleepHours', label: 'Avg Sleep Duration', unit: 'hrs/night' },
  { key: 'practiceTestsTaken', label: 'Practice Tests', unit: 'tests' },
  { key: 'mathMidterm', label: 'Math Midterm', unit: '%' },
  { key: 'physicsMidterm', label: 'Physics Midterm', unit: '%' },
  { key: 'csMidterm', label: 'CS Midterm', unit: '%' },
  { key: 'chemistryMidterm', label: 'Chemistry Midterm', unit: '%' },
  { key: 'englishMidterm', label: 'English Midterm', unit: '%' },
];

export function extractGlobalVector(f: StudentFeatures): number[] {
  return [
    f.studyHoursPerWeek,
    f.attendanceRate,
    f.assignmentCompletion,
    f.previousGpa,
    f.sleepHours,
    f.practiceTestsTaken,
    f.subjectMidterms.math,
    f.subjectMidterms.physics,
    f.subjectMidterms.cs,
    f.subjectMidterms.chemistry,
    f.subjectMidterms.english,
  ];
}

export function extractSubjectVector(f: StudentFeatures, subject: SubjectKey): number[] {
  const otherAvg =
    SUBJECT_KEYS.filter((k) => k !== subject).reduce((s, k) => s + f.subjectMidterms[k], 0) /
    (SUBJECT_KEYS.length - 1);
  return [
    f.subjectMidterms[subject],
    f.subjectStudyHours[subject],
    f.attendanceRate,
    f.assignmentCompletion,
    f.previousGpa,
    f.sleepHours,
    f.practiceTestsTaken,
    otherAvg,
  ];
}

export function getMidtermAverage(f: StudentFeatures): number {
  return (
    SUBJECT_KEYS.reduce((s, k) => s + f.subjectMidterms[k] * SUBJECT_META[k].creditWeight, 0)
  );
}

// --- Standardization ---

function fitScaler(X: number[][]): StandardScaler {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const means = new Array(d).fill(0);
  const stds = new Array(d).fill(1);

  if (n === 0) return { means, stds };

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) means[j] += X[i][j];
  }
  for (let j = 0; j < d; j++) means[j] /= n;

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      const diff = X[i][j] - means[j];
      stds[j] += diff * diff;
    }
  }
  for (let j = 0; j < d; j++) {
    const variance = (stds[j] - 1) / Math.max(1, n);
    stds[j] = variance > 1e-8 ? Math.sqrt(variance) : 1;
  }

  return { means, stds };
}

function transformVector(x: number[], scaler: StandardScaler): number[] {
  return x.map((v, j) => (v - scaler.means[j]) / scaler.stds[j]);
}

function transformMatrix(X: number[][], scaler: StandardScaler): number[][] {
  return X.map((row) => transformVector(row, scaler));
}

// --- Linear Algebra Solver (Gaussian Elimination with Partial Pivoting) ---

function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const absVal = Math.abs(M[r][col]);
      if (absVal > maxVal) {
        maxVal = absVal;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }
    const pivot = Math.abs(M[col][col]) < 1e-10 ? 1e-10 : M[col][col];
    for (let r = col + 1; r < n; r++) {
      const factor = M[r][col] / pivot;
      for (let c = col; c <= n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let sum = M[i][n];
    for (let j = i + 1; j < n; j++) {
      sum -= M[i][j] * x[j];
    }
    const diag = Math.abs(M[i][i]) < 1e-10 ? 1e-10 : M[i][i];
    x[i] = sum / diag;
  }
  return x;
}

// --- Regression Evaluation Helper ---

function evaluateRegression(
  weights: number[],
  bias: number,
  scaler: StandardScaler,
  trainX: number[][],
  trainY: number[],
  testX: number[][],
  testY: number[],
  testStudents: StudentRecord[],
  lossHistory: { epoch: number; mse: number }[]
): TrainedRegressor {
  const predictRaw = (x: number[]) => {
    const z = transformVector(x, scaler);
    let sum = bias;
    for (let j = 0; j < weights.length; j++) sum += weights[j] * z[j];
    return sum;
  };

  const computeR2 = (X: number[][], Y: number[]) => {
    const meanY = Y.reduce((s, v) => s + v, 0) / Math.max(1, Y.length);
    let ssRes = 0;
    let ssTot = 0;
    for (let i = 0; i < Y.length; i++) {
      const pred = predictRaw(X[i]);
      ssRes += (Y[i] - pred) ** 2;
      ssTot += (Y[i] - meanY) ** 2;
    }
    return ssTot > 1e-8 ? 1 - ssRes / ssTot : 0;
  };

  const testPoints: RegressionPoint[] = [];
  let absErrSum = 0;
  let sqErrSum = 0;

  for (let i = 0; i < testY.length; i++) {
    const pred = clamp(predictRaw(testX[i]), 0, 100);
    const actual = testY[i];
    const residual = actual - pred;
    absErrSum += Math.abs(residual);
    sqErrSum += residual * residual;
    testPoints.push({
      studentId: testStudents[i]?.id ?? `T-${i}`,
      studentName: testStudents[i]?.name ?? `Sample ${i}`,
      actual: round1(actual),
      predicted: round1(pred),
      residual: round1(residual),
    });
  }

  const nTest = Math.max(1, testY.length);
  return {
    weights,
    bias,
    scaler,
    r2: round2(computeR2(testX, testY)),
    trainR2: round2(computeR2(trainX, trainY)),
    mae: round2(absErrSum / nTest),
    rmse: round2(Math.sqrt(sqErrSum / nTest)),
    testPoints,
    lossHistory,
  };
}

// --- 1A. Ridge Linear Regression (Closed-Form Normal Equation) ---

function trainRidgeRegression(
  trainX: number[][],
  trainY: number[],
  testX: number[][],
  testY: number[],
  testStudents: StudentRecord[],
  lambda: number
): TrainedRegressor {
  const scaler = fitScaler(trainX);
  const Z = transformMatrix(trainX, scaler);
  const n = Z.length;
  const d = Z[0].length;
  const p = d + 1; // index 0 is bias

  // Build (Z_aug^T Z_aug + lambda * I_no_bias) and Z_aug^T y
  const XtX: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  const Xty: number[] = new Array(p).fill(0);

  for (let i = 0; i < n; i++) {
    const row = [1, ...Z[i]];
    const y = trainY[i];
    for (let r = 0; r < p; r++) {
      Xty[r] += row[r] * y;
      for (let c = r; c < p; c++) {
        XtX[r][c] += row[r] * row[c];
      }
    }
  }
  for (let r = 0; r < p; r++) {
    for (let c = 0; c < r; c++) {
      XtX[r][c] = XtX[c][r];
    }
    if (r > 0) {
      XtX[r][r] += lambda;
    }
  }

  const theta = solveLinearSystem(XtX, Xty);
  const bias = theta[0];
  const weights = theta.slice(1);

  return evaluateRegression(weights, bias, scaler, trainX, trainY, testX, testY, testStudents, []);
}

// --- 1B. Batch Gradient Descent Linear Regression ---

function trainGradientDescentRegression(
  trainX: number[][],
  trainY: number[],
  testX: number[][],
  testY: number[],
  testStudents: StudentRecord[],
  learningRate: number,
  epochs: number,
  lambda: number
): TrainedRegressor {
  const scaler = fitScaler(trainX);
  const Z = transformMatrix(trainX, scaler);
  const n = Z.length;
  const d = Z[0].length;

  const weights = new Array(d).fill(0);
  let bias = trainY.reduce((s, v) => s + v, 0) / Math.max(1, n);
  const lossHistory: { epoch: number; mse: number }[] = [];
  const stepSample = Math.max(1, Math.floor(epochs / 35));

  for (let epoch = 1; epoch <= epochs; epoch++) {
    const gradW = new Array(d).fill(0);
    let gradB = 0;
    let sqErr = 0;

    for (let i = 0; i < n; i++) {
      let pred = bias;
      for (let j = 0; j < d; j++) pred += weights[j] * Z[i][j];
      const err = pred - trainY[i];
      sqErr += err * err;
      gradB += err;
      for (let j = 0; j < d; j++) gradW[j] += err * Z[i][j];
    }

    bias -= (learningRate / n) * gradB;
    for (let j = 0; j < d; j++) {
      weights[j] -= learningRate * (gradW[j] / n + (lambda / n) * weights[j]);
    }

    if (epoch === 1 || epoch === epochs || epoch % stepSample === 0) {
      lossHistory.push({ epoch, mse: round2(sqErr / n) });
    }
  }

  return evaluateRegression(
    weights,
    bias,
    scaler,
    trainX,
    trainY,
    testX,
    testY,
    testStudents,
    lossHistory
  );
}

// --- Classification Evaluation Helper ---

function evaluateClassification(
  actualIndices: number[],
  predIndices: number[],
  scaler: StandardScaler,
  lossHistory: { epoch: number; loss: number }[],
  weights?: number[][],
  biases?: number[]
): TrainedClassifier {
  const k = TIER_ORDER.length;
  const cm: number[][] = Array.from({ length: k }, () => new Array(k).fill(0));
  let correct = 0;

  for (let i = 0; i < actualIndices.length; i++) {
    const a = actualIndices[i];
    const p = predIndices[i];
    cm[a][p] += 1;
    if (a === p) correct += 1;
  }

  const classMetrics: ClassMetricRow[] = TIER_ORDER.map((tier, c) => {
    const tp = cm[c][c];
    let fp = 0;
    let fn = 0;
    let support = 0;
    for (let i = 0; i < k; i++) {
      support += cm[c][i];
      if (i !== c) {
        fn += cm[c][i];
        fp += cm[i][c];
      }
    }
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return {
      tier,
      precision: round2(precision),
      recall: round2(recall),
      f1: round2(f1),
      support,
    };
  });

  const activeClasses = classMetrics.filter((m) => m.support > 0);
  const denom = Math.max(1, activeClasses.length);
  const macroPrecision = round2(activeClasses.reduce((s, m) => s + m.precision, 0) / denom);
  const macroRecall = round2(activeClasses.reduce((s, m) => s + m.recall, 0) / denom);
  const macroF1 = round2(activeClasses.reduce((s, m) => s + m.f1, 0) / denom);

  return {
    accuracy: round2(correct / Math.max(1, actualIndices.length)),
    macroPrecision,
    macroRecall,
    macroF1,
    confusionMatrix: cm,
    classMetrics,
    lossHistory,
    weights,
    biases,
    scaler,
  };
}

function softmaxVec(logits: number[]): number[] {
  const maxL = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxL));
  const sum = exps.reduce((s, v) => s + v, 0);
  return exps.map((v) => v / sum);
}

// --- 2A. Multinomial Logistic Regression (Softmax) ---

function trainSoftmaxClassifier(
  trainX: number[][],
  trainY: number[],
  testX: number[][],
  testY: number[],
  learningRate: number,
  epochs: number,
  lambda: number
): TrainedClassifier {
  const scaler = fitScaler(trainX);
  const Z = transformMatrix(trainX, scaler);
  const n = Z.length;
  const d = Z[0].length;
  const numClasses = TIER_ORDER.length;

  const W: number[][] = Array.from({ length: numClasses }, () => new Array(d).fill(0));
  const b: number[] = new Array(numClasses).fill(0);
  const lossHistory: { epoch: number; loss: number }[] = [];
  const stepSample = Math.max(1, Math.floor(epochs / 35));
  const effLr = Math.max(0.08, learningRate * 2.2);

  for (let epoch = 1; epoch <= epochs; epoch++) {
    const gradW: number[][] = Array.from({ length: numClasses }, () => new Array(d).fill(0));
    const gradB: number[] = new Array(numClasses).fill(0);
    let totalLoss = 0;

    for (let i = 0; i < n; i++) {
      const logits = new Array(numClasses);
      for (let c = 0; c < numClasses; c++) {
        let s = b[c];
        for (let j = 0; j < d; j++) s += W[c][j] * Z[i][j];
        logits[c] = s;
      }
      const probs = softmaxVec(logits);
      const yIdx = trainY[i];
      totalLoss -= Math.log(Math.max(1e-8, probs[yIdx]));

      for (let c = 0; c < numClasses; c++) {
        const diff = probs[c] - (c === yIdx ? 1 : 0);
        gradB[c] += diff;
        for (let j = 0; j < d; j++) {
          gradW[c][j] += diff * Z[i][j];
        }
      }
    }

    for (let c = 0; c < numClasses; c++) {
      b[c] -= (effLr / n) * gradB[c];
      for (let j = 0; j < d; j++) {
        W[c][j] -= effLr * (gradW[c][j] / n + (lambda * 0.05 * W[c][j]) / n);
      }
    }

    if (epoch === 1 || epoch === epochs || epoch % stepSample === 0) {
      lossHistory.push({ epoch, loss: round2(totalLoss / n) });
    }
  }

  const testZ = transformMatrix(testX, scaler);
  const predTest = testZ.map((z) => {
    const logits = W.map((wRow, c) => {
      let s = b[c];
      for (let j = 0; j < d; j++) s += wRow[j] * z[j];
      return s;
    });
    const probs = softmaxVec(logits);
    let best = 0;
    for (let c = 1; c < numClasses; c++) if (probs[c] > probs[best]) best = c;
    return best;
  });

  return evaluateClassification(testY, predTest, scaler, lossHistory, W, b);
}

// --- 2B. k-Nearest Neighbors Classifier ---

function knnPredictProbs(
  zQuery: number[],
  trainZ: number[][],
  trainY: number[],
  k: number
): { probs: number[]; neighborIndices: { index: number; distance: number }[] } {
  const dists = trainZ.map((z, idx) => {
    let sumSq = 0;
    for (let j = 0; j < zQuery.length; j++) {
      const diff = zQuery[j] - z[j];
      sumSq += diff * diff;
    }
    return { index: idx, distance: Math.sqrt(sumSq) };
  });
  dists.sort((a, b) => a.distance - b.distance);
  const topK = dists.slice(0, Math.min(k, dists.length));

  // Distance-weighted voting
  const weights = new Array(TIER_ORDER.length).fill(0);
  let totalW = 0;
  for (const nb of topK) {
    const w = 1 / (nb.distance + 0.15);
    weights[trainY[nb.index]] += w;
    totalW += w;
  }

  return {
    probs: weights.map((w) => (totalW > 0 ? w / totalW : 0.25)),
    neighborIndices: topK,
  };
}

function trainKnnClassifier(
  trainX: number[][],
  trainY: number[],
  testX: number[][],
  testY: number[],
  k: number
): TrainedClassifier {
  const scaler = fitScaler(trainX);
  const trainZ = transformMatrix(trainX, scaler);
  const testZ = transformMatrix(testX, scaler);

  const predTest = testZ.map((z) => {
    const { probs } = knnPredictProbs(z, trainZ, trainY, k);
    let best = 0;
    for (let c = 1; c < probs.length; c++) if (probs[c] > probs[best]) best = c;
    return best;
  });

  return evaluateClassification(testY, predTest, scaler, []);
}

// --- 2C. Per-Subject Binary Logistic Classifier (Weak Subject Identification) ---

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

function trainBinaryLogistic(
  trainX: number[][],
  trainY: number[], // 1 = weak, 0 = safe
  testX: number[][],
  testY: number[],
  lambda: number
): BinaryLogisticModel {
  const scaler = fitScaler(trainX);
  const Z = transformMatrix(trainX, scaler);
  const n = Z.length;
  const d = Z[0].length;

  const weights = new Array(d).fill(0);
  let bias = 0;
  const lr = 0.25;
  const epochs = 220;

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = new Array(d).fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      let z = bias;
      for (let j = 0; j < d; j++) z += weights[j] * Z[i][j];
      const p = sigmoid(z);
      const err = p - trainY[i];
      gradB += err;
      for (let j = 0; j < d; j++) gradW[j] += err * Z[i][j];
    }

    bias -= (lr / n) * gradB;
    for (let j = 0; j < d; j++) {
      weights[j] -= lr * (gradW[j] / n + (lambda * 0.08 * weights[j]) / n);
    }
  }

  const testZ = transformMatrix(testX, scaler);
  let correct = 0;
  for (let i = 0; i < testZ.length; i++) {
    let z = bias;
    for (let j = 0; j < d; j++) z += weights[j] * testZ[i][j];
    const pred = sigmoid(z) >= 0.5 ? 1 : 0;
    if (pred === testY[i]) correct++;
  }

  const posCount = trainY.reduce((s, v) => s + v, 0);

  return {
    weights,
    bias,
    scaler,
    accuracy: round2(correct / Math.max(1, testZ.length)),
    positiveRate: round2(posCount / Math.max(1, n)),
  };
}

// --- Master Training Pipeline ---

export function trainMLSuite(
  students: StudentRecord[],
  params: ModelHyperparams
): TrainedMLSuite {
  const start = performance.now();

  // Deterministic stratified-like split using index stride so every split has balanced tiers
  const trainStudents: StudentRecord[] = [];
  const testStudents: StudentRecord[] = [];
  const testInterval = Math.max(2, Math.round(1 / Math.max(0.1, 1 - params.trainSplitRatio)));

  students.forEach((student, idx) => {
    if (idx % testInterval === 0 && testStudents.length < Math.ceil(students.length * (1 - params.trainSplitRatio))) {
      testStudents.push(student);
    } else {
      trainStudents.push(student);
    }
  });

  if (testStudents.length < 4 && students.length > 6) {
    testStudents.push(...trainStudents.splice(-4));
  }

  const trainX = trainStudents.map((s) => extractGlobalVector(s.features));
  const testX = testStudents.map((s) => extractGlobalVector(s.features));
  const trainYReg = trainStudents.map((s) => s.actualFinalScore);
  const testYReg = testStudents.map((s) => s.actualFinalScore);

  const trainYCls = trainStudents.map((s) => TIER_ORDER.indexOf(s.actualTier));
  const testYCls = testStudents.map((s) => TIER_ORDER.indexOf(s.actualTier));

  const ridgeRegressor = trainRidgeRegression(
    trainX,
    trainYReg,
    testX,
    testYReg,
    testStudents,
    params.ridgeLambda
  );

  const gdRegressor = trainGradientDescentRegression(
    trainX,
    trainYReg,
    testX,
    testYReg,
    testStudents,
    params.learningRate,
    params.epochs,
    params.ridgeLambda
  );

  const softmaxClassifier = trainSoftmaxClassifier(
    trainX,
    trainYCls,
    testX,
    testYCls,
    params.learningRate,
    params.epochs,
    params.ridgeLambda
  );

  const knnClassifier = trainKnnClassifier(
    trainX,
    trainYCls,
    testX,
    testYCls,
    params.knnK
  );

  // Per-subject regressors & weak-subject binary classifiers
  const subjectRegressors = {} as Record<SubjectKey, TrainedRegressor>;
  const weakSubjectClassifiers = {} as Record<SubjectKey, BinaryLogisticModel>;
  const cohortSubjectAverages = {} as Record<SubjectKey, number>;

  SUBJECT_KEYS.forEach((subject) => {
    const sTrainX = trainStudents.map((s) => extractSubjectVector(s.features, subject));
    const sTestX = testStudents.map((s) => extractSubjectVector(s.features, subject));
    const sTrainY = trainStudents.map((s) => s.actualSubjectFinals[subject]);
    const sTestY = testStudents.map((s) => s.actualSubjectFinals[subject]);

    subjectRegressors[subject] = trainRidgeRegression(
      sTrainX,
      sTrainY,
      sTestX,
      sTestY,
      testStudents,
      params.ridgeLambda
    );

    const wTrainY = sTrainY.map((score) => (score < params.weakThreshold ? 1 : 0));
    const wTestY = sTestY.map((score) => (score < params.weakThreshold ? 1 : 0));

    weakSubjectClassifiers[subject] = trainBinaryLogistic(
      sTrainX,
      wTrainY,
      sTestX,
      wTestY,
      params.ridgeLambda
    );

    cohortSubjectAverages[subject] = round1(
      students.reduce((acc, st) => acc + st.actualSubjectFinals[subject], 0) /
        Math.max(1, students.length)
    );
  });

  const cohortOverallAverage = round1(
    students.reduce((acc, st) => acc + st.actualFinalScore, 0) / Math.max(1, students.length)
  );

  // Build 2D Decision Boundary Projection (Midterm Average vs Attendance Rate)
  // Train a dedicated 2D Softmax / k-NN classifier on (midtermAvg, attendanceRate) so the 2D boundary is mathematically faithful
  const train2D = trainStudents.map((s) => [
    getMidtermAverage(s.features),
    s.features.attendanceRate,
  ]);
  const test2D = testStudents.map((s) => [
    getMidtermAverage(s.features),
    s.features.attendanceRate,
  ]);
  const cls2D = trainSoftmaxClassifier(train2D, trainYCls, test2D, testYCls, 0.2, 220, 0.5);
  const scaler2D = cls2D.scaler;
  const train2DZ = transformMatrix(train2D, scaler2D);

  const decisionBoundary: DecisionBoundaryCell[] = [];
  const xSteps = 22;
  const ySteps = 16;
  for (let xi = 0; xi < xSteps; xi++) {
    const xVal = 35 + (xi / (xSteps - 1)) * 63; // 35..98 midterm avg
    for (let yi = 0; yi < ySteps; yi++) {
      const yVal = 45 + (yi / (ySteps - 1)) * 55; // 45..100 attendance
      const z = transformVector([xVal, yVal], scaler2D);

      let probs: number[];
      if (params.classificationAlgorithm === 'knn') {
        probs = knnPredictProbs(z, train2DZ, trainYCls, params.knnK).probs;
      } else {
        const logits = cls2D.weights!.map((wRow, c) => cls2D.biases![c] + wRow[0] * z[0] + wRow[1] * z[1]);
        probs = softmaxVec(logits);
      }

      let bestIdx = 0;
      for (let c = 1; c < probs.length; c++) if (probs[c] > probs[bestIdx]) bestIdx = c;
      decisionBoundary.push({
        xVal,
        yVal,
        tier: TIER_ORDER[bestIdx],
        confidence: probs[bestIdx],
      });
    }
  }

  const boundaryPoints = testStudents.map((s) => {
    const xVal = round1(getMidtermAverage(s.features));
    const yVal = s.features.attendanceRate;
    const z = transformVector([xVal, yVal], scaler2D);
    let probs: number[];
    if (params.classificationAlgorithm === 'knn') {
      probs = knnPredictProbs(z, train2DZ, trainYCls, params.knnK).probs;
    } else {
      const logits = cls2D.weights!.map((wRow, c) => cls2D.biases![c] + wRow[0] * z[0] + wRow[1] * z[1]);
      probs = softmaxVec(logits);
    }
    let bestIdx = 0;
    for (let c = 1; c < probs.length; c++) if (probs[c] > probs[bestIdx]) bestIdx = c;

    return {
      id: s.id,
      name: s.name,
      xVal,
      yVal,
      actualTier: s.actualTier,
      predictedTier: TIER_ORDER[bestIdx],
    };
  });

  return {
    trainCount: trainStudents.length,
    testCount: testStudents.length,
    featureSpecs: GLOBAL_FEATURE_SPECS,
    ridgeRegressor,
    gdRegressor,
    subjectRegressors,
    softmaxClassifier,
    knnClassifier,
    weakSubjectClassifiers,
    cohortSubjectAverages,
    cohortOverallAverage,
    decisionBoundary,
    boundaryPoints,
    trainedAtMs: Math.max(1, Math.round(performance.now() - start)),
  };
}

// --- Real-Time Student Inference & Weak Subject Diagnosis ---

export function predictStudentPerformance(
  features: StudentFeatures,
  suite: TrainedMLSuite,
  students: StudentRecord[],
  params: ModelHyperparams
): StudentPrediction {
  const activeReg =
    params.regressionAlgorithm === 'ridge' ? suite.ridgeRegressor : suite.gdRegressor;
  const xGlobal = extractGlobalVector(features);
  const zGlobal = transformVector(xGlobal, activeReg.scaler);

  let rawScore = activeReg.bias;
  const featureContributions: FeatureContribution[] = [];

  for (let j = 0; j < GLOBAL_FEATURE_SPECS.length; j++) {
    const contrib = activeReg.weights[j] * zGlobal[j];
    rawScore += contrib;
    featureContributions.push({
      key: GLOBAL_FEATURE_SPECS[j].key,
      label: GLOBAL_FEATURE_SPECS[j].label,
      rawValue: xGlobal[j],
      unit: GLOBAL_FEATURE_SPECS[j].unit,
      weight: round2(activeReg.weights[j]),
      contribution: round2(contrib),
    });
  }

  featureContributions.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));

  const predictedScore = round1(clamp(rawScore, 15, 100));
  const predictedGpa = scoreToGpa(predictedScore);
  const margin = 1.64 * activeReg.rmse;
  const confidenceLow = round1(clamp(predictedScore - margin, 0, 100));
  const confidenceHigh = round1(clamp(predictedScore + margin, 0, 100));

  // Classification probabilities
  const trainX = students.map((s) => extractGlobalVector(s.features));
  const trainYCls = students.map((s) => TIER_ORDER.indexOf(s.actualTier));

  let probsArray: number[];
  const knnScaler = suite.knnClassifier.scaler;
  const trainZAll = transformMatrix(trainX, knnScaler);
  const zQueryKnn = transformVector(xGlobal, knnScaler);
  const knnRes = knnPredictProbs(zQueryKnn, trainZAll, trainYCls, params.knnK);

  if (params.classificationAlgorithm === 'knn') {
    probsArray = knnRes.probs;
  } else {
    const sm = suite.softmaxClassifier;
    const zSm = transformVector(xGlobal, sm.scaler);
    const logits = sm.weights!.map((wRow, c) => {
      let s = sm.biases![c];
      for (let j = 0; j < zSm.length; j++) s += wRow[j] * zSm[j];
      return s;
    });
    probsArray = softmaxVec(logits);
  }

  const tierProbabilities = {} as Record<PerformanceTier, number>;
  let bestTierIdx = 0;
  TIER_ORDER.forEach((tier, c) => {
    tierProbabilities[tier] = round2(probsArray[c]);
    if (probsArray[c] > probsArray[bestTierIdx]) bestTierIdx = c;
  });

  // Per-subject Regression + Binary Weak-Subject Classification
  const subjectDiagnostics: SubjectDiagnostic[] = SUBJECT_KEYS.map((subject) => {
    const meta = SUBJECT_META[subject];
    const xSub = extractSubjectVector(features, subject);

    const reg = suite.subjectRegressors[subject];
    const zSubReg = transformVector(xSub, reg.scaler);
    let predSub = reg.bias;
    for (let j = 0; j < reg.weights.length; j++) predSub += reg.weights[j] * zSubReg[j];
    const predictedFinal = round1(clamp(predSub, 15, 100));

    const bin = suite.weakSubjectClassifiers[subject];
    const zSubBin = transformVector(xSub, bin.scaler);
    let logit = bin.bias;
    for (let j = 0; j < bin.weights.length; j++) logit += bin.weights[j] * zSubBin[j];
    const weakProbability = round2(sigmoid(logit));

    const cohortAvg = suite.cohortSubjectAverages[subject];
    const deltaFromCohort = round1(predictedFinal - cohortAvg);
    const gapToMastery = round1(Math.max(0, params.weakThreshold - predictedFinal));
    const isWeak = predictedFinal < params.weakThreshold || weakProbability >= 0.5;

    let severity: SubjectDiagnostic['severity'];
    if (predictedFinal < params.weakThreshold - 8 || weakProbability >= 0.72) {
      severity = 'Critical';
    } else if (isWeak || predictedFinal < params.weakThreshold + 5) {
      severity = 'Watch';
    } else if (predictedFinal >= 85) {
      severity = 'Strong';
    } else {
      severity = 'Nominal';
    }

    // Identify primary root cause for this subject
    const midterm = features.subjectMidterms[subject];
    const subHours = features.subjectStudyHours[subject];
    let primaryDriver = 'Balanced academic indicators';
    let recommendation = `Maintain ${subHours.toFixed(1)} hrs/wk review cadence and weekly concept checks.`;

    if (midterm < params.weakThreshold - 4) {
      primaryDriver = `Low midterm foundation (${midterm}%)`;
      const targetAdd = round1(Math.max(1.5, Math.min(4.0, (params.weakThreshold - predictedFinal) / 2.2)));
      recommendation = `Reallocate +${targetAdd} hrs/wk to foundational problem sets and schedule guided midterm remediation.`;
    } else if (subHours < 2.2) {
      primaryDriver = `Under-allocated study time (${subHours.toFixed(1)} hrs/wk)`;
      recommendation = `Increase weekly ${meta.shortLabel} practice from ${subHours.toFixed(1)} to ${(subHours + 2.0).toFixed(1)} hrs/wk.`;
    } else if (features.attendanceRate < 75) {
      primaryDriver = `Attendance drag (${features.attendanceRate}%)`;
      recommendation = `Raising lecture attendance above 85% recovers an estimated +3.5 pts in ${meta.shortLabel}.`;
    } else if (features.assignmentCompletion < 72) {
      primaryDriver = `Incomplete coursework (${features.assignmentCompletion}%)`;
      recommendation = `Prioritize pending ${meta.shortLabel} problem sets before exam prep to lift mastery.`;
    } else if (isWeak) {
      primaryDriver = `Below cohort benchmark (${deltaFromCohort > 0 ? '+' : ''}${deltaFromCohort} pts)`;
      recommendation = `Add 2 targeted practice exams and peer study sessions focused on ${meta.shortLabel}.`;
    }

    return {
      subject,
      label: meta.label,
      shortLabel: meta.shortLabel,
      code: meta.code,
      midtermScore: midterm,
      studyHours: subHours,
      predictedFinal,
      cohortAvg,
      deltaFromCohort,
      weakProbability,
      isWeak,
      severity,
      gapToMastery,
      primaryDriver,
      recommendation,
    };
  });

  // Sort weakest first so weak subjects surface immediately
  const sortedDiagnostics = [...subjectDiagnostics].sort(
    (a, b) => a.predictedFinal - b.predictedFinal
  );

  const weakSubjects = sortedDiagnostics.filter((d) => d.isWeak);

  const nearestNeighbors = knnRes.neighborIndices.slice(0, 4).map((nb) => ({
    student: students[nb.index],
    distance: round2(nb.distance),
  }));

  return {
    predictedScore,
    predictedGpa,
    confidenceLow,
    confidenceHigh,
    predictedTier: TIER_ORDER[bestTierIdx],
    tierProbabilities,
    featureContributions,
    subjectDiagnostics: sortedDiagnostics,
    weakSubjects,
    nearestNeighbors,
  };
}
