import {
  PerformanceTier,
  SUBJECT_KEYS,
  SUBJECT_META,
  StudentFeatures,
  StudentRecord,
  SubjectKey,
} from './types';

const FIRST_NAMES = [
  'Aarav', 'Maya', 'Liam', 'Sophia', 'Noah', 'Priya', 'Ethan', 'Zoe',
  'Lucas', 'Hannah', 'Mateo', 'Chloe', 'Daniel', 'Ananya', 'Caleb', 'Nadia',
  'Julian', 'Elena', 'Rohan', 'Grace', 'Owen', 'Claire', 'Leo', 'Amara',
  'Samuel', 'Layla', 'Isaac', 'Kira', 'Henry', 'Meera', 'Nathan', 'Tessa',
  'Victor', 'Sienna', 'Gabriel', 'Iris', 'Adrian', 'Riya', 'Felix', 'Nora',
];

const LAST_NAMES = [
  'Patel', 'Chen', 'Okafor', 'Martinez', 'Kim', 'Anderson', 'Sharma', 'Brooks',
  'Alvarez', 'Nguyen', 'Bennett', 'Kulkarni', 'Foster', 'Sato', 'Hayes', 'Rivera',
  'Singh', 'Mitchell', 'Lin', 'Campbell', 'Desai', 'Cooper', 'Morales', 'Turner',
  'Bhatia', 'Morgan', 'Rossi', 'Kowalski', 'Vargas', 'Sullivan',
];

const COHORTS = ['Fall 2025 · Section A', 'Fall 2025 · Section B', 'Spring 2026 · Section A', 'Spring 2026 · Section B'];

// Deterministic Mulberry32 PRNG for reproducible training data
function createRng(seed: number) {
  let a = seed >>> 0;
  return function next(): number {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng: () => number, mean = 0, std = 1): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  return mean + z * std;
}

export function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

export function round1(val: number): number {
  return Math.round(val * 10) / 10;
}

export function round2(val: number): number {
  return Math.round(val * 100) / 100;
}

export function scoreToTier(score: number): PerformanceTier {
  if (score >= 85) return 'Distinction';
  if (score >= 70) return 'Proficient';
  if (score >= 55) return 'Developing';
  return 'At-Risk';
}

export function scoreToGpa(score: number): number {
  if (score >= 93) return 4.0;
  if (score <= 40) return 1.0;
  return round2(clamp(1.0 + ((score - 40) / 53) * 3.0, 1.0, 4.0));
}

export function generateDefaultDataset(count = 120): StudentRecord[] {
  const rng = createRng(20260417);
  const students: StudentRecord[] = [];

  for (let i = 0; i < count; i++) {
    // Diverse student archetypes so classification tiers and subject weaknesses are well represented
    const roll = rng();
    let baseAptitude: number;
    let studyBase: number;
    let attendBase: number;
    let assignBase: number;
    let sleepBase: number;

    if (roll < 0.24) {
      // High achiever
      baseAptitude = gaussian(rng, 88, 5);
      studyBase = gaussian(rng, 24, 4);
      attendBase = gaussian(rng, 94, 4);
      assignBase = gaussian(rng, 93, 5);
      sleepBase = gaussian(rng, 7.6, 0.7);
    } else if (roll < 0.58) {
      // Solid proficient student (often with 1-2 weaker subjects)
      baseAptitude = gaussian(rng, 76, 6);
      studyBase = gaussian(rng, 16, 4);
      attendBase = gaussian(rng, 85, 7);
      assignBase = gaussian(rng, 82, 8);
      sleepBase = gaussian(rng, 7.1, 0.9);
    } else if (roll < 0.82) {
      // Developing / inconsistent student
      baseAptitude = gaussian(rng, 63, 6);
      studyBase = gaussian(rng, 10.5, 3.5);
      attendBase = gaussian(rng, 74, 9);
      assignBase = gaussian(rng, 68, 10);
      sleepBase = gaussian(rng, 6.4, 1.1);
    } else {
      // At-risk student
      baseAptitude = gaussian(rng, 49, 6);
      studyBase = gaussian(rng, 5.5, 2.5);
      attendBase = gaussian(rng, 60, 9);
      assignBase = gaussian(rng, 52, 11);
      sleepBase = gaussian(rng, 5.7, 1.0);
    }

    const studyHoursPerWeek = round1(clamp(studyBase, 2, 35));
    const attendanceRate = round1(clamp(attendBase, 45, 100));
    const assignmentCompletion = round1(clamp(assignBase, 35, 100));
    const sleepHours = round1(clamp(sleepBase, 4.5, 9.5));
    const previousGpa = round2(
      clamp(1.2 + (baseAptitude / 100) * 2.75 + gaussian(rng, 0, 0.22), 1.5, 4.0)
    );
    const practiceTestsTaken = Math.round(
      clamp((studyHoursPerWeek / 35) * 12 + gaussian(rng, 1.5, 2.2), 0, 15)
    );

    // Subject profile specialization (STEM vs Humanities vs Quant dip)
    const specialization = rng();
    const subjectBias: Record<SubjectKey, number> = {
      math: 0,
      physics: 0,
      cs: 0,
      chemistry: 0,
      english: 0,
    };

    if (specialization < 0.25) {
      // Strong Humanities, weaker Quantitative STEM
      subjectBias.math = -14;
      subjectBias.physics = -12;
      subjectBias.english = +10;
    } else if (specialization < 0.5) {
      // Strong CS & Math, weaker Chemistry & English
      subjectBias.cs = +10;
      subjectBias.math = +6;
      subjectBias.chemistry = -13;
      subjectBias.english = -9;
    } else if (specialization < 0.72) {
      // Strong Life Sciences/Chem, weaker CS & Physics
      subjectBias.chemistry = +9;
      subjectBias.english = +5;
      subjectBias.cs = -14;
      subjectBias.physics = -10;
    } else {
      // Balanced with random single-subject dip
      const weakKey = SUBJECT_KEYS[Math.floor(rng() * SUBJECT_KEYS.length)];
      subjectBias[weakKey] = -15;
    }

    const subjectMidterms = {} as Record<SubjectKey, number>;
    const subjectStudyHours = {} as Record<SubjectKey, number>;
    const actualSubjectFinals = {} as Record<SubjectKey, number>;

    // Allocate weekly study hours across subjects proportionally with slight bias
    const rawHours: number[] = SUBJECT_KEYS.map((k) => {
      const biasHours = subjectBias[k] < -8 ? -0.9 : subjectBias[k] > 5 ? 0.8 : 0;
      return Math.max(0.4, studyHoursPerWeek / 5 + biasHours + gaussian(rng, 0, 0.9));
    });
    const rawSum = rawHours.reduce((s, v) => s + v, 0);

    SUBJECT_KEYS.forEach((key, idx) => {
      const hrs = round1(clamp((rawHours[idx] / rawSum) * studyHoursPerWeek, 0.4, 12));
      subjectStudyHours[key] = hrs;

      const mid = round1(
        clamp(baseAptitude + subjectBias[key] + gaussian(rng, 0, 5.5), 25, 100)
      );
      subjectMidterms[key] = mid;

      // Ground-truth generative process for subject final exam score
      // Captures realistic causal effect of midterm, subject study hours, attendance, assignments, sleep, and practice tests
      const sleepPenalty = sleepHours < 6.0 ? (6.0 - sleepHours) * 2.2 : sleepHours > 8.8 ? (sleepHours - 8.8) * 1.1 : 0;
      const finalSub =
        0.54 * mid +
        1.55 * hrs +
        0.15 * attendanceRate +
        0.14 * assignmentCompletion +
        1.8 * previousGpa +
        0.38 * practiceTestsTaken -
        sleepPenalty -
        4.2 +
        gaussian(rng, 0, 3.4);

      actualSubjectFinals[key] = round1(clamp(finalSub, 22, 100));
    });

    // Weighted overall final score across subjects
    const weightedFinal = SUBJECT_KEYS.reduce(
      (acc, k) => acc + actualSubjectFinals[k] * SUBJECT_META[k].creditWeight,
      0
    );
    const actualFinalScore = round1(clamp(weightedFinal, 25, 100));
    const actualTier = scoreToTier(actualFinalScore);

    const first = FIRST_NAMES[i % FIRST_NAMES.length];
    const last = LAST_NAMES[(i * 7 + Math.floor(i / FIRST_NAMES.length)) % LAST_NAMES.length];

    const features: StudentFeatures = {
      studyHoursPerWeek,
      attendanceRate,
      assignmentCompletion,
      previousGpa,
      sleepHours,
      practiceTestsTaken,
      subjectMidterms,
      subjectStudyHours,
    };

    students.push({
      id: `STU-${String(1001 + i)}`,
      name: `${first} ${last}`,
      cohort: COHORTS[i % COHORTS.length],
      features,
      actualFinalScore,
      actualSubjectFinals,
      actualTier,
    });
  }

  return students;
}

export const DEFAULT_PRESET_PROFILES: {
  id: string;
  label: string;
  summary: string;
  features: StudentFeatures;
}[] = [
  {
    id: 'stem-gap',
    label: 'Strong CS, Quantitative Gap',
    summary: 'High programming aptitude but struggling in Mathematics and Physics.',
    features: {
      studyHoursPerWeek: 15.5,
      attendanceRate: 84,
      assignmentCompletion: 81,
      previousGpa: 3.15,
      sleepHours: 6.8,
      practiceTestsTaken: 6,
      subjectMidterms: { math: 54, physics: 57, cs: 91, chemistry: 74, english: 83 },
      subjectStudyHours: { math: 1.6, physics: 1.9, cs: 5.5, chemistry: 3.0, english: 3.5 },
    },
  },
  {
    id: 'at-risk-attendance',
    label: 'At-Risk Attendance Drop',
    summary: 'Low attendance and assignment backlog creating broad subject risk.',
    features: {
      studyHoursPerWeek: 6.5,
      attendanceRate: 58,
      assignmentCompletion: 51,
      previousGpa: 2.25,
      sleepHours: 5.4,
      practiceTestsTaken: 2,
      subjectMidterms: { math: 48, physics: 52, cs: 61, chemistry: 46, english: 67 },
      subjectStudyHours: { math: 1.0, physics: 1.0, cs: 1.8, chemistry: 0.9, english: 1.8 },
    },
  },
  {
    id: 'honor-roll',
    label: 'Distinction Candidate',
    summary: 'Consistent study cadence, strong sleep hygiene, and balanced mastery.',
    features: {
      studyHoursPerWeek: 25.0,
      attendanceRate: 96,
      assignmentCompletion: 95,
      previousGpa: 3.85,
      sleepHours: 7.8,
      practiceTestsTaken: 11,
      subjectMidterms: { math: 91, physics: 88, cs: 93, chemistry: 86, english: 89 },
      subjectStudyHours: { math: 5.5, physics: 5.0, cs: 5.5, chemistry: 4.5, english: 4.5 },
    },
  },
  {
    id: 'borderline-chem',
    label: 'Single-Subject Drag (Chemistry)',
    summary: 'Proficient across most courses with isolated weakness in Chemistry.',
    features: {
      studyHoursPerWeek: 18.0,
      attendanceRate: 88,
      assignmentCompletion: 86,
      previousGpa: 3.35,
      sleepHours: 7.2,
      practiceTestsTaken: 7,
      subjectMidterms: { math: 81, physics: 78, cs: 84, chemistry: 51, english: 82 },
      subjectStudyHours: { math: 4.0, physics: 3.8, cs: 4.4, chemistry: 1.4, english: 4.4 },
    },
  },
];

export function exportStudentsToCsv(students: StudentRecord[]): string {
  const headers = [
    'id',
    'name',
    'cohort',
    'studyHoursPerWeek',
    'attendanceRate',
    'assignmentCompletion',
    'previousGpa',
    'sleepHours',
    'practiceTestsTaken',
    'mathMidterm',
    'physicsMidterm',
    'csMidterm',
    'chemistryMidterm',
    'englishMidterm',
    'mathHours',
    'physicsHours',
    'csHours',
    'chemistryHours',
    'englishHours',
    'actualFinalScore',
    'actualTier',
  ];

  const rows = students.map((s) =>
    [
      s.id,
      `"${s.name.replace(/"/g, '""')}"`,
      `"${s.cohort.replace(/"/g, '""')}"`,
      s.features.studyHoursPerWeek,
      s.features.attendanceRate,
      s.features.assignmentCompletion,
      s.features.previousGpa,
      s.features.sleepHours,
      s.features.practiceTestsTaken,
      s.features.subjectMidterms.math,
      s.features.subjectMidterms.physics,
      s.features.subjectMidterms.cs,
      s.features.subjectMidterms.chemistry,
      s.features.subjectMidterms.english,
      s.features.subjectStudyHours.math,
      s.features.subjectStudyHours.physics,
      s.features.subjectStudyHours.cs,
      s.features.subjectStudyHours.chemistry,
      s.features.subjectStudyHours.english,
      s.actualFinalScore,
      s.actualTier,
    ].join(',')
  );

  return [headers.join(','), ...rows].join('\n');
}

export function parseCsvToStudents(csvText: string): { records: StudentRecord[]; error?: string } {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);

  if (lines.length < 2) {
    return { records: [], error: 'CSV must include a header row and at least one student row.' };
  }

  const headers = lines[0].split(',').map((h) => h.trim().replace(/^"|"$/g, '').toLowerCase());
  const idx = (name: string) => headers.indexOf(name.toLowerCase());

  const required = ['name', 'studyhoursperweek', 'attendancerate', 'assignmentcompletion', 'previousgpa'];
  for (const req of required) {
    if (idx(req) === -1) {
      return {
        records: [],
        error: `Missing required column "${req}". Download the template CSV to inspect expected headers.`,
      };
    }
  }

  const records: StudentRecord[] = [];
  for (let i = 1; i < lines.length; i++) {
    // Handle quoted values lightly
    const cols = lines[i].match(/(".*?"|[^",\s]+)(?=\s*,|\s*$)/g) || lines[i].split(',');
    const clean = (index: number, fallback: string) =>
      index >= 0 && cols[index] !== undefined ? cols[index].trim().replace(/^"|"$/g, '') : fallback;
    const num = (index: number, fallback: number, min: number, max: number) => {
      const parsed = Number(clean(index, String(fallback)));
      return Number.isFinite(parsed) ? clamp(parsed, min, max) : fallback;
    };

    const name = clean(idx('name'), `Imported Student ${i}`);
    const studyHoursPerWeek = round1(num(idx('studyhoursperweek'), 15, 2, 35));
    const attendanceRate = round1(num(idx('attendancerate'), 80, 45, 100));
    const assignmentCompletion = round1(num(idx('assignmentcompletion'), 78, 35, 100));
    const previousGpa = round2(num(idx('previousgpa'), 3.0, 1.5, 4.0));
    const sleepHours = round1(num(idx('sleephours'), 7.0, 4.5, 9.5));
    const practiceTestsTaken = Math.round(num(idx('practiceteststaken'), 5, 0, 15));

    const defaultMid = round1(clamp(previousGpa * 22 + 5, 35, 95));
    const subjectMidterms: Record<SubjectKey, number> = {
      math: round1(num(idx('mathmidterm'), defaultMid, 20, 100)),
      physics: round1(num(idx('physicsmidterm'), defaultMid, 20, 100)),
      cs: round1(num(idx('csmidterm'), defaultMid, 20, 100)),
      chemistry: round1(num(idx('chemistrymidterm'), defaultMid, 20, 100)),
      english: round1(num(idx('englishmidterm'), defaultMid, 20, 100)),
    };

    const defaultSubHrs = round1(studyHoursPerWeek / 5);
    const subjectStudyHours: Record<SubjectKey, number> = {
      math: round1(num(idx('mathhours'), defaultSubHrs, 0.4, 12)),
      physics: round1(num(idx('physicshours'), defaultSubHrs, 0.4, 12)),
      cs: round1(num(idx('cshours'), defaultSubHrs, 0.4, 12)),
      chemistry: round1(num(idx('chemistryhours'), defaultSubHrs, 0.4, 12)),
      english: round1(num(idx('englishhours'), defaultSubHrs, 0.4, 12)),
    };

    const actualSubjectFinals = {} as Record<SubjectKey, number>;
    SUBJECT_KEYS.forEach((k) => {
      const est =
        0.54 * subjectMidterms[k] +
        1.55 * subjectStudyHours[k] +
        0.15 * attendanceRate +
        0.14 * assignmentCompletion +
        1.8 * previousGpa +
        0.38 * practiceTestsTaken -
        4.2;
      actualSubjectFinals[k] = round1(clamp(est, 22, 100));
    });

    const computedFinal = round1(
      SUBJECT_KEYS.reduce((s, k) => s + actualSubjectFinals[k] * SUBJECT_META[k].creditWeight, 0)
    );
    const actualFinalScore = round1(num(idx('actualfinalscore'), computedFinal, 20, 100));

    records.push({
      id: clean(idx('id'), `IMP-${String(100 + i)}`),
      name,
      cohort: clean(idx('cohort'), 'Imported Cohort'),
      features: {
        studyHoursPerWeek,
        attendanceRate,
        assignmentCompletion,
        previousGpa,
        sleepHours,
        practiceTestsTaken,
        subjectMidterms,
        subjectStudyHours,
      },
      actualFinalScore,
      actualSubjectFinals,
      actualTier: scoreToTier(actualFinalScore),
      isCustom: true,
    });
  }

  return { records };
}
