export const meta = {
  name: 'pareto-verify',
  description: 'Independently check the Pareto fronts of runner-coordinate formulas: blind re-scoring, blind best-possible, adversarial attempts to beat the fronts',
  phases: [
    { title: 'Verify', detail: 'blind re-scoring, blind best possible, three front-beating searches' },
  ],
}

const ROOT = '1-algzoo-second-argmax-432/mode-runner/hide/formula_search'
const DEFS = `
DEFINITIONS (all work is on the 432-parameter second-argmax RNN of this workspace; read CLAUDE.md at the workspace root for context).
- Network: h_t = ReLU(w x_t + W h_{t-1}), h_{-1} = 0, no biases. Weights and a runner: 1-algzoo-second-argmax-432/mechanistic-report/hide/common.py (w, W, ORD = the 13 non-pulse neurons). The runner coordinate is zeta = Re(LEFT["runner"]) . h_t[ORD] with LEFT from 1-algzoo-second-argmax-432/mechanistic-report/hide/modes.py; the target is y = zeta / w[4] (w[4] = 10.157). The final state after x_0..x_t equals the state after 10 inputs (0,...,0, x_0..x_t) exactly, so you may pad with zeros in front. Import with sys.dont_write_bytecode = True or python -B.
- Population of states: t uniform on {2,...,9}; x_0..x_t iid N(0,1).
- M_t, S_t = largest and second largest of x_0..x_t; M_{t-1}, S_{t-1} the same for x_0..x_{t-1}; M_{t-2}, S_{t-2} for x_0..x_{t-2}. At t = 2, S_{t-2} does not exist: its value is taken as 0 and its age as 2 (the age of M_{t-2} = x_0). Ages are counted back from the current step t: the input x_{t-a} has age a. a(M_t) is the age of M_t, etc. v+ = max(v,0), v- = min(v,0).
- Seven cases by (a(M_t), a(S_t)), each 0, 1 or >1: (0,1), (0,>1), (1,0), (1,>1), (>1,0), (>1,1), and the main case (>1,>1). ((0,0) and (1,1) cannot occur.)
- Allowed quantities: main case: M_t, S_t, a(M_t), a(S_t) only. Other cases: M_t, M_{t-1}, M_{t-2}, S_t, S_{t-1}, S_{t-2}, x_t, x_{t-1}, and the ages of the first six (not t itself).
- A formula is a sum of terms. A term is c * f(ages) * v, where v is the positive or negative part of one allowed value and f is a closed-form function of allowed ages that is NOT an indicator (no 1[...] terms, no lookup tables or piecewise definitions by age). A cosine with a free phase, c*cos(omega*u - phi), counts as ONE term (it has 2 fitted numbers); a fixed-phase cosine also counts as one term. Special cases per (a(M_t), a(S_t)) are allowed, so each case has its own formula.
- Score: "variance left within the case" = E[(y - f)^2] over the states of that case, divided by the variance of y over that case's states. The best possible value is E[Var(y | allowed quantities)] / Var(y within the case).
- The lead's Pareto fronts (for each number of terms k the best formula found; a front formula leaves less than every formula with fewer terms) are in ${ROOT}/pareto_fronts.md. Coefficients there are rounded to 2-4 digits; cosine terms are printed as A*cos(omega*(u - phi)) with phi in steps.
- Use inputs iid N(0,1) only. Use your own random seeds, not 1, 2 or 5 (the lead's fit and test sets).
- Put every script you write in ${ROOT}/<your folder> (given below) and run Python with -B. Keep the whole task under about 25 minutes of wall-clock time (the machine may sleep; long runs die). Modal is available (see the user's global CLAUDE.md for the Windows environment variables) if you need more compute. You cannot write .md files; return your report as your final text.
`

const BLIND = `You must NOT open these files of the lead (they hold the lead's implementation, and the point is an independent one): ${ROOT}/fs_common.py, fs_search.py, fs_modal.py, best_possible.py, best_possible.txt (except where told below), show_results.py, spec.json, results_*.json, make_spec.py, smoke_local.py.`

const TASKS = [
  {
    label: 'reproduce-A', folder: 'v_reproduce_A', cases: '(0,1), (0,>1), (1,0)',
  },
  {
    label: 'reproduce-B', folder: 'v_reproduce_B', cases: '(1,>1), (>1,0), (>1,1), (>1,>1)',
  },
]

const reproducePrompt = t => `${DEFS}
${BLIND}
Your folder: ${ROOT}/${t.folder}.

TASK: independently re-score the lead's Pareto-front formulas for the cases ${t.cases}, from the formula text in pareto_fronts.md alone.
1. Write your own generator of states and of all the quantities above (follow the definitions literally; do not look at the lead's code).
2. For every formula of those cases in pareto_fronts.md with at most 8 terms, and the last (largest) formula of each case:
   (a) evaluate it with the printed coefficients on at least 2,000,000 fresh states of the case and report the variance left within the case;
   (b) refit its coefficients by least squares (a cosine term with free phase becomes a cos column and a sin column with the same argument) on at least 2,000,000 fresh states of the case, and score on at least 2,000,000 other fresh states.
3. Report a table: case, number of terms, the lead's test (seed 2) value, your value with printed coefficients, your refit value. Flag every refit value that differs from the lead's by more than 3% relative (or more than 0.01 percentage points when the values are below 0.3%), and say what you think causes it (e.g. a wrong reading of the printed formula, a different definition, rounding of printed coefficients).
4. Also check each formula's text against the rules: only allowed quantities for its case, no indicator terms, and that the identities between quantities the lead lists for each case hold on your states (e.g. in case (0,1), S_t = M_{t-1}). Report any violation.
Return a concise report with the table and your verdict.`

const bestPrompt = `${DEFS}
${BLIND}
Your folder: ${ROOT}/v_best_possible.

TASK: independently estimate the best possible variance left in each of the seven cases, V = E[Var(y | allowed quantities)] / Var(y within the case), without looking at the lead's estimate first.
- Work out yourself which quantities the allowed ones fix (in the special cases, think about which inputs and ages they determine), derive an exact conditional sampler (draw fresh states from the population given the allowed quantities of a sampled state) or another unbiased estimator, and verify it: the fixed quantities must be unchanged in every drawn state, and the means of quantities that are not fixed (t, y) over drawn states must agree with natural states (z-scores).
- Use groups of at least 16 drawn states and at least 50,000 groups per case; report V within the case in percent with a standard error, for all seven cases.
- ONLY AFTER you have your numbers, read ${ROOT}/best_possible.txt (the lead's values) and compare. Report agreement or disagreement per case, with your explanation for any difference beyond 3 standard errors.
Return a concise report.`

const BEAT = [
  { label: 'beat-main', folder: 'v_beat_main', cases: 'the main case (>1,>1)', kmax: 6 },
  { label: 'beat-special-A', folder: 'v_beat_special_A', cases: '(0,1), (0,>1), (1,0)', kmax: 5 },
  { label: 'beat-special-B', folder: 'v_beat_special_B', cases: '(1,>1), (>1,0), (>1,1)', kmax: 5 },
]

const beatPrompt = b => `${DEFS}
Your folder: ${ROOT}/${b.folder}. For this task you MAY read all of the lead's code and data in ${ROOT} (fs_common.py builds the lead's candidate set of terms: functions of ages from the network's eigenvalues, a list of age arguments, products in the main case; fs_search.py does the search: exact best subsets for 1-3 terms, beam search of width 5000 with swap refinement beyond; the Gram matrices of the fit set (seed 1) and test sets (seeds 2, 5) are on the Modal volume "runner-pareto" as gram_c<case>_s<seed>.npz with keys G, b, yy, sy, n, gid, columns in the order of spec.json; case numbers: 0 (0,1), 1 (0,>1), 2 (1,0), 3 (1,>1), 4 (>1,0), 5 (>1,1), 6 (>1,>1)).

TASK: try hard to BEAT the lead's Pareto fronts for ${b.cases}, for 1 to ${b.kmax} terms: find a formula within the rules with k terms that leaves less variance (on fresh test states) than the lead's front formula with k terms. Two directions, report both:
1. Search failures inside the lead's candidate set: a k-term subset of the lead's candidate terms with lower fit RSS than the lead's best (e.g. exhaustive search for k = 4 where feasible with a smarter algorithm such as branch and bound, many random restarts with swap moves, simulated annealing, or a different beam). For k <= 3 the lead's search is exact, so report only k >= 4 there unless you find an error.
2. Gaps in the candidate set: terms within the rules that are not in it, e.g. cosines or exponentials with a frequency or decay rate fitted freely instead of fixed at the network's eigenvalues, other argument combinations of the ages (sums, a(S_t) - 2 a(M_t), ...), products of two non-decay functions of different ages, other smooth functions (e.g. 1/(1+u), log(1+u)), or (in the special cases) other functions of the allowed values that are still of degree 1 in the inputs (e.g. max(x_t, S_{t-1})). Nonlinear parameters you fit count as fitted numbers, not as terms; say how many there are.
For every candidate that beats the front, report: case, k, the formula (readable), its variance left within the case on at least 2,000,000 fresh test states (your own seed), the lead's value, and the number of fitted numbers. Also report what you tried that did NOT beat the front, so the lead knows what was ruled out. Do not count improvements smaller than 0.002 percentage points (noise). Be honest if nothing beats the front.
Return a concise report.`

phase('Verify')
const jobs = [
  ...TASKS.map(t => () => agent(reproducePrompt(t), { label: t.label, phase: 'Verify' })),
  () => agent(bestPrompt, { label: 'best-possible', phase: 'Verify' }),
  ...BEAT.map(b => () => agent(beatPrompt(b), { label: b.label, phase: 'Verify' })),
]
const results = await parallel(jobs)
const labels = [...TASKS.map(t => t.label), 'best-possible', ...BEAT.map(b => b.label)]
return labels.map((l, i) => ({ label: l, report: results[i] }))
