/-
  SupportGateDominance.lean — Pillar I (T2) of Cover-TTC
  Pure Init-only Lean 4.37.0 formalization (0 Mathlib, 0 sorryAx, 0 native_decide,
  0 grind, 0 Classical.choice; #print axioms ⊆ {propext, Quot.sound}).

  Proves:
  1. Anti-Trash Obstruction & Support-Gate Dominance (T2a):
     - Constructive 4-point witness where unweighted Gonzalez wastes verifier budget
       on a q=0 hallucination outlier and misses the true solution basin zStar,
       whereas Support-Gated Q-Cover picks 0 trash and hits zStar at distance 0.
     - Universal Zero-Trash Guarantee: Support-Gated Q-Cover never selects any
       candidate with q(x) < tau.
  2. Exact Weighted Metric k-Center 2-Approximation via Plesnik's Heaviest-Uncovered
     Threshold Algorithm (T2b):
     - Executable `plesnikSelect` produces at most `k` centers and achieves weighted
       covering radius `max_{x ∈ pts} w(x) * d(x, S) ≤ 2 * r` whenever ANY `k`-center
       set achieves weighted covering radius `≤ r`.
-/

namespace CoverTTC.SupportGateDominance

/-- A finite metric space on `Fin n` with exact `Nat`-valued distances. -/
structure FinMetricSpace (n : Nat) where
  d : Fin n → Fin n → Nat
  d_self : ∀ x, d x x = 0
  d_symm : ∀ x y, d x y = d y x
  d_tri : ∀ x y z, d x z ≤ d x y + d y z

/-! ### Part 1: Constructive Pigeonhole Principle (`0` Classical.choice) -/

def findPreimage : ∀ {m k : Nat}, (Fin m → Fin k) → Fin k → Option (Fin m)
  | 0, _, _, _ => none
  | m + 1, _, f, v =>
    match Nat.decEq (f ⟨m, Nat.lt_succ_self m⟩).val v.val with
    | isTrue _ => some ⟨m, Nat.lt_succ_self m⟩
    | isFalse _ =>
      match findPreimage (fun i : Fin m => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) v with
      | some j => some ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩
      | none => none

theorem findPreimage_some {m k : Nat} (f : Fin m → Fin k) (v : Fin k) (i : Fin m)
    (h : findPreimage f v = some i) : f i = v := by
  induction m with
  | zero => exact Fin.elim0 i
  | succ m ih =>
    unfold findPreimage at h
    cases hEq : Nat.decEq (f ⟨m, Nat.lt_succ_self m⟩).val v.val with
    | isTrue hval =>
      rw [hEq] at h; injection h with hi; rw [← hi]; exact Fin.ext hval
    | isFalse _ =>
      rw [hEq] at h
      cases hRec : findPreimage (fun j : Fin m => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) v with
      | none => rw [hRec] at h; cases h
      | some j =>
        rw [hRec] at h; injection h with hi; rw [← hi]
        exact ih (fun j : Fin m => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) j hRec

theorem findPreimage_none {m k : Nat} (f : Fin m → Fin k) (v : Fin k)
    (h : findPreimage f v = none) : ∀ i : Fin m, (f i).val ≠ v.val := by
  induction m with
  | zero => intro i; exact Fin.elim0 i
  | succ m ih =>
    intro i
    unfold findPreimage at h
    cases hEq : Nat.decEq (f ⟨m, Nat.lt_succ_self m⟩).val v.val with
    | isTrue _ => rw [hEq] at h; cases h
    | isFalse hne =>
      rw [hEq] at h
      cases hRec : findPreimage (fun j : Fin m => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) v with
      | some _ => rw [hRec] at h; cases h
      | none =>
        cases Nat.decEq i.val m with
        | isTrue heq =>
          have hi : i = ⟨m, Nat.lt_succ_self m⟩ := Fin.ext heq
          rw [hi]; exact hne
        | isFalse hne_i =>
          have hlt : i.val < m := Nat.lt_of_le_of_ne (Nat.le_of_lt_succ i.isLt) hne_i
          exact ih (fun j : Fin m => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) hRec ⟨i.val, hlt⟩

def punchOut {k : Nat} (v x : Fin (k + 1)) (hne : x.val ≠ v.val) : Fin k :=
  match Nat.decLt x.val v.val with
  | isTrue hlt => ⟨x.val, Nat.lt_of_lt_of_le hlt (Nat.le_of_lt_succ v.isLt)⟩
  | isFalse hge =>
    have hgt : v.val < x.val := Nat.lt_of_le_of_ne (Nat.le_of_not_lt hge) (fun he => hne he.symm)
    have hpos : 0 < x.val := Nat.lt_of_le_of_lt (Nat.zero_le v.val) hgt
    ⟨x.val - 1, Nat.sub_lt_left_of_lt_add hpos (Nat.add_comm k 1 ▸ x.isLt)⟩

theorem punchOut_inj {k : Nat} (v x y : Fin (k + 1))
    (hx : x.val ≠ v.val) (hy : y.val ≠ v.val)
    (h : punchOut v x hx = punchOut v y hy) : x = y := by
  have hval : (punchOut v x hx).val = (punchOut v y hy).val := congrArg Fin.val h
  unfold punchOut at hval
  cases hxv : Nat.decLt x.val v.val with
  | isTrue hlt_x =>
    rw [hxv] at hval
    cases hyv : Nat.decLt y.val v.val with
    | isTrue _ => rw [hyv] at hval; exact Fin.ext hval
    | isFalse hge_y =>
      rw [hyv] at hval
      have hgt_y : v.val < y.val :=
        Nat.lt_of_le_of_ne (Nat.le_of_not_lt hge_y) (fun he => hy he.symm)
      have hv_le : v.val ≤ y.val - 1 := Nat.le_sub_one_of_lt hgt_y
      dsimp only at hval
      have hx_ge_v : v.val ≤ x.val := by rw [hval]; exact hv_le
      exact False.elim (Nat.not_lt_of_ge hx_ge_v hlt_x)
  | isFalse hge_x =>
    rw [hxv] at hval
    cases hyv : Nat.decLt y.val v.val with
    | isTrue hlt_y =>
      rw [hyv] at hval
      have hgt_x : v.val < x.val :=
        Nat.lt_of_le_of_ne (Nat.le_of_not_lt hge_x) (fun he => hx he.symm)
      have hv_le : v.val ≤ x.val - 1 := Nat.le_sub_one_of_lt hgt_x
      dsimp only at hval
      have hy_ge_v : v.val ≤ y.val := by rw [← hval]; exact hv_le
      exact False.elim (Nat.not_lt_of_ge hy_ge_v hlt_y)
    | isFalse hge_y =>
      rw [hyv] at hval
      have hgt_x : v.val < x.val :=
        Nat.lt_of_le_of_ne (Nat.le_of_not_lt hge_x) (fun he => hx he.symm)
      have hgt_y : v.val < y.val :=
        Nat.lt_of_le_of_ne (Nat.le_of_not_lt hge_y) (fun he => hy he.symm)
      have hpx : 0 < x.val := Nat.lt_of_le_of_lt (Nat.zero_le _) hgt_x
      have hpy : 0 < y.val := Nat.lt_of_le_of_lt (Nat.zero_le _) hgt_y
      dsimp only at hval
      have h1 : x.val - 1 + 1 = x.val := Nat.sub_add_cancel hpx
      have h2 : y.val - 1 + 1 = y.val := Nat.sub_add_cancel hpy
      exact Fin.ext (by rw [← h1, ← h2, hval])

theorem fin_pigeonhole : ∀ {k : Nat} (f : Fin (k + 1) → Fin k),
    ∃ i j : Fin (k + 1), i.val < j.val ∧ f i = f j
  | 0, f => Fin.elim0 (f ⟨0, Nat.zero_lt_succ 0⟩)
  | k + 1, f => by
    let last : Fin (k + 2) := ⟨k + 1, Nat.lt_succ_self (k + 1)⟩
    let v : Fin (k + 1) := f last
    let fInit : Fin (k + 1) → Fin (k + 1) := fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
    cases hFind : findPreimage fInit v with
    | some i =>
      have hi : f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ = f last := findPreimage_some fInit v i hFind
      exact ⟨⟨i.val, Nat.lt_succ_of_lt i.isLt⟩, last, i.isLt, hi⟩
    | none =>
      have hAvoid : ∀ i : Fin (k + 1), (fInit i).val ≠ v.val := findPreimage_none fInit v hFind
      let g : Fin (k + 1) → Fin k := fun i => punchOut v (fInit i) (hAvoid i)
      rcases fin_pigeonhole g with ⟨i, j, hij, hgeq⟩
      have hfeq : fInit i = fInit j := punchOut_inj v (fInit i) (fInit j) (hAvoid i) (hAvoid j) hgeq
      exact ⟨⟨i.val, Nat.lt_succ_of_lt i.isLt⟩, ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩, hij, hfeq⟩

/-! ### Part 2: Support-Gated Farthest-Point Packing & Anti-Trash Dominance (T2a) -/

def distToSet {n : Nat} (M : FinMetricSpace n) (c0 : Fin n) : List (Fin n) → Fin n → Nat
  | [], x => M.d x c0
  | c :: cs, x => min (M.d x c) (distToSet M c0 cs x)

theorem distToSet_le_mem {n : Nat} (M : FinMetricSpace n) (c0 : Fin n) (cs : List (Fin n))
    (x c : Fin n) (hmem : c ∈ c0 :: cs) : distToSet M c0 cs x ≤ M.d x c := by
  induction cs with
  | nil =>
    cases hmem with
    | head => exact Nat.le_refl _
    | tail _ h => cases h
  | cons a rest ih =>
    unfold distToSet
    cases hmem with
    | head => exact Nat.le_trans (Nat.min_le_right _ _) (ih (List.Mem.head _))
    | tail _ h1 =>
      cases h1 with
      | head => exact Nat.min_le_left _ _
      | tail _ hrest => exact Nat.le_trans (Nat.min_le_right _ _) (ih (List.Mem.tail _ hrest))

theorem distToSet_cons_le {n : Nat} (M : FinMetricSpace n) (c0 a : Fin n) (cs : List (Fin n))
    (x : Fin n) : distToSet M c0 (a :: cs) x ≤ distToSet M c0 cs x :=
  Nat.min_le_right _ _

/-- Distance to a possibly-empty center list (returns `none` iff center list is empty). -/
def distToOpt {n : Nat} (M : FinMetricSpace n) : List (Fin n) → Fin n → Option Nat
  | [], _ => none
  | c :: cs, x => some (distToSet M c cs x)

def argmaxDistAux {n : Nat} (M : FinMetricSpace n) (c0 : Fin n) (cs : List (Fin n))
    (best : Fin n) : List (Fin n) → Fin n
  | [] => best
  | y :: ys =>
    match Nat.decLt (distToSet M c0 cs best) (distToSet M c0 cs y) with
    | isTrue _ => argmaxDistAux M c0 cs y ys
    | isFalse _ => argmaxDistAux M c0 cs best ys

theorem argmaxDistAux_mem {n : Nat} (M : FinMetricSpace n) (c0 : Fin n) (cs : List (Fin n))
    (best : Fin n) (ys : List (Fin n)) :
    argmaxDistAux M c0 cs best ys ∈ best :: ys := by
  induction ys generalizing best with
  | nil => exact List.Mem.head _
  | cons y ys ih =>
    unfold argmaxDistAux
    cases Nat.decLt (distToSet M c0 cs best) (distToSet M c0 cs y) with
    | isTrue _ => exact List.Mem.tail _ (ih y)
    | isFalse _ =>
      rcases List.mem_cons.mp (ih best) with hhead | hr
      · rw [hhead]; exact List.Mem.head _
      · exact List.Mem.tail _ (List.Mem.tail _ hr)

def gonzalezExtra {n : Nat} (M : FinMetricSpace n) (p0 : Fin n) (ps : List (Fin n))
    (c0 : Fin n) : Nat → List (Fin n)
  | 0 => []
  | steps + 1 =>
    let prev := gonzalezExtra M p0 ps c0 steps
    let nxt := argmaxDistAux M c0 prev p0 ps
    nxt :: prev

/-- Filter candidate pool to calibrated plausible support `M_tau = {x : q(x) >= tau}`. -/
def plausibleSupport {n : Nat} (q : Fin n → Nat) (tau : Nat) : List (Fin n) → List (Fin n)
  | [] => []
  | x :: xs =>
    match Nat.decLe tau (q x) with
    | isTrue _ => x :: plausibleSupport q tau xs
    | isFalse _ => plausibleSupport q tau xs

theorem mem_plausibleSupport_qual {n : Nat} (q : Fin n → Nat) (tau : Nat)
    (pts : List (Fin n)) (x : Fin n) (h : x ∈ plausibleSupport q tau pts) :
    tau ≤ q x := by
  induction pts with
  | nil => cases h
  | cons y ys ih =>
    unfold plausibleSupport at h
    cases hle : Nat.decLe tau (q y) with
    | isTrue hy =>
      rw [hle] at h
      rcases List.mem_cons.mp h with rfl | hr
      · exact hy
      · exact ih hr
    | isFalse _ =>
      rw [hle] at h
      exact ih h

/-- Count how many selected centers violate the quality support threshold (`q c < tau`). -/
def trashCount {n : Nat} (q : Fin n → Nat) (tau : Nat) : List (Fin n) → Nat
  | [] => 0
  | c :: cs =>
    (match Nat.decLt (q c) tau with | isTrue _ => 1 | isFalse _ => 0) + trashCount q tau cs

theorem trashCount_zero_of_forall {n : Nat} (q : Fin n → Nat) (tau : Nat)
    (S : List (Fin n)) (h : ∀ c : Fin n, c ∈ S → tau ≤ q c) :
    trashCount q tau S = 0 := by
  induction S with
  | nil => rfl
  | cons c cs ih =>
    unfold trashCount
    have hc : tau ≤ q c := h c (List.Mem.head _)
    have hnot : ¬ q c < tau := Nat.not_lt_of_ge hc
    have hrest : trashCount q tau cs = 0 := ih (fun x hx => h x (List.Mem.tail _ hx))
    cases hlt : Nat.decLt (q c) tau with
    | isTrue hbad => exact False.elim (hnot hbad)
    | isFalse _ =>
      rw [hrest]

/-- Support-Gated Farthest-Point Packing (`Q-Cover` Mode 1): runs Gonzalez strictly inside
    the calibrated plausible support `c0 :: plausibleSupport q tau pts`. -/
def supportGatedExtra {n : Nat} (M : FinMetricSpace n) (q : Fin n → Nat) (tau : Nat)
    (pts : List (Fin n)) (c0 : Fin n) (steps : Nat) : List (Fin n) :=
  gonzalezExtra M c0 (plausibleSupport q tau pts) c0 steps

/-- **Theorem T2a-1 (Universal Zero-Trash Guarantee).**
    For ANY finite metric space `M`, quality scorer `q`, threshold `tau`, pool `pts`,
    and plausible seed `c0` (`tau ≤ q c0`), Support-Gated `Q-Cover` NEVER selects a trash
    candidate (`trashCount = 0`). -/
theorem supportGated_zero_trash {n : Nat} (M : FinMetricSpace n) (q : Fin n → Nat) (tau : Nat)
    (pts : List (Fin n)) (c0 : Fin n) (hc0 : tau ≤ q c0) (steps : Nat) :
    trashCount q tau (c0 :: supportGatedExtra M q tau pts c0 steps) = 0 := by
  apply trashCount_zero_of_forall
  have hsub : ∀ c : Fin n, c ∈ supportGatedExtra M q tau pts c0 steps → tau ≤ q c := by
    unfold supportGatedExtra
    induction steps with
    | zero => intro _ hc; cases hc
    | succ s ih =>
      intro c hc
      unfold gonzalezExtra at hc
      rcases List.mem_cons.mp hc with rfl | hprev
      · have hmem := argmaxDistAux_mem M c0 (gonzalezExtra M c0 (plausibleSupport q tau pts) c0 s)
          c0 (plausibleSupport q tau pts)
        rcases List.mem_cons.mp hmem with heq | hps
        · rw [heq]; exact hc0
        · exact mem_plausibleSupport_qual q tau pts _ hps
      · exact ih c hprev
  intro c hc
  rcases List.mem_cons.mp hc with rfl | hrest
  · exact hc0
  · exact hsub c hrest

/-- Concrete 4-point Anti-Trash Witness:
    - `0`: dominant wrong mode (`q = 90`)
    - `1`: near-duplicate of wrong mode (`q = 85`, `d(0,1)=1`)
    - `2`: true solution basin `zStar` (`q = 60 ≥ tau = 50`, `d(0,2)=4`)
    - `3`: far-flung hallucination trash outlier (`q = 0 < tau = 50`, `d(*,3)=100`) -/
def antiTrashDist (x y : Fin 4) : Nat :=
  match x.val, y.val with
  | 0, 0 => 0 | 1, 1 => 0 | 2, 2 => 0 | 3, 3 => 0
  | 0, 1 => 1 | 1, 0 => 1
  | 0, 2 => 4 | 2, 0 => 4
  | 1, 2 => 4 | 2, 1 => 4
  | _, 3 => 100 | 3, _ => 100
  | _, _ => 0

def antiTrashMetric : FinMetricSpace 4 where
  d := antiTrashDist
  d_self := by decide
  d_symm := by decide
  d_tri := by decide

def antiTrashQ (x : Fin 4) : Nat :=
  match x.val with
  | 0 => 90
  | 1 => 85
  | 2 => 60
  | _ => 0

/-- **Theorem T2a-2 (Constructive Anti-Trash Obstruction & Support-Gate Dominance).**
    On `antiTrashMetric` with budget `k = 2` (`steps = 1`), threshold `tau = 50`, and seed `0`:
    1. Unweighted Gonzalez picks the `q = 0` trash outlier (`trashCount = 1`) and MISSES
       the true solution basin `zStar = 2` (`distToSet = 4 > 0`).
    2. Support-Gated `Q-Cover` picks `0` trash (`trashCount = 0`) and HITS `zStar = 2`
       at exact distance `0`. -/
theorem antiTrash_dominance :
    let p0 : Fin 4 := ⟨0, by decide⟩
    let p1 : Fin 4 := ⟨1, by decide⟩
    let zStar : Fin 4 := ⟨2, by decide⟩
    let pTrash : Fin 4 := ⟨3, by decide⟩
    let pool : List (Fin 4) := [p0, p1, zStar, pTrash]
    let unw := gonzalezExtra antiTrashMetric p0 [p1, zStar, pTrash] p0 1
    let gated := supportGatedExtra antiTrashMetric antiTrashQ 50 pool p0 1
    trashCount antiTrashQ 50 (p0 :: unw) = 1 ∧
    distToSet antiTrashMetric p0 unw zStar = 4 ∧
    trashCount antiTrashQ 50 (p0 :: gated) = 0 ∧
    distToSet antiTrashMetric p0 gated zStar = 0 := by
  decide

/-! ### Part 3: Weighted Metric k-Center 2-Approximation via Plesnik Threshold Algorithm (T2b) -/

/-- Weighted distance from `x` to a center list `S` (empty `S` leaves every point uncovered). -/
def isUncovered {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat) (thresh : Nat)
    (S : List (Fin n)) (x : Fin n) : Bool :=
  match S with
  | [] => true
  | c0 :: cs => decide (thresh < w x * distToSet M c0 cs x)

/-- Find the heaviest uncovered point in `pts` (highest `w x` among `isUncovered = true`),
    returning `none` iff every point in `pts` is already covered (`w x * d(x, S) ≤ thresh`). -/
def heaviestUncovered {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat) (thresh : Nat)
    (S : List (Fin n)) : List (Fin n) → Option (Fin n)
  | [] => none
  | x :: xs =>
    match isUncovered M w thresh S x with
    | false => heaviestUncovered M w thresh S xs
    | true =>
      match heaviestUncovered M w thresh S xs with
      | none => some x
      | some best =>
        match Nat.decLt (w best) (w x) with
        | isTrue _ => some x
        | isFalse _ => some best

theorem heaviestUncovered_none {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat) (thresh : Nat)
    (S pts : List (Fin n)) (h : heaviestUncovered M w thresh S pts = none) :
    ∀ x : Fin n, x ∈ pts → isUncovered M w thresh S x = false := by
  induction pts with
  | nil => intro _ hx; cases hx
  | cons y ys ih =>
    intro x hx
    unfold heaviestUncovered at h
    cases hu : isUncovered M w thresh S y with
    | false =>
      rw [hu] at h
      rcases List.mem_cons.mp hx with rfl | hys
      · exact hu
      · exact ih h x hys
    | true =>
      rw [hu] at h
      cases hrec : heaviestUncovered M w thresh S ys with
      | none => rw [hrec] at h; cases h
      | some best =>
        rw [hrec] at h
        dsimp only at h
        cases hcmp : Nat.decLt (w best) (w y) with
        | isTrue _ => rw [hcmp] at h; cases h
        | isFalse _ => rw [hcmp] at h; cases h

theorem heaviestUncovered_some {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat) (thresh : Nat)
    (S pts : List (Fin n)) (u : Fin n) (h : heaviestUncovered M w thresh S pts = some u) :
    u ∈ pts ∧ isUncovered M w thresh S u = true ∧
    ∀ z : Fin n, z ∈ pts → isUncovered M w thresh S z = true → w z ≤ w u := by
  induction pts generalizing u with
  | nil => unfold heaviestUncovered at h; cases h
  | cons y ys ih =>
    unfold heaviestUncovered at h
    cases hu : isUncovered M w thresh S y with
    | false =>
      rw [hu] at h
      rcases ih u h with ⟨hmem, hunc, hmax⟩
      refine ⟨List.Mem.tail _ hmem, hunc, ?_⟩
      intro z hz hzu
      rcases List.mem_cons.mp hz with rfl | hys
      · rw [hu] at hzu; cases hzu
      · exact hmax z hys hzu
    | true =>
      rw [hu] at h
      cases hrec : heaviestUncovered M w thresh S ys with
      | none =>
        rw [hrec] at h
        injection h with hyu
        subst hyu
        refine ⟨List.Mem.head _, hu, ?_⟩
        intro z hz hzu
        rcases List.mem_cons.mp hz with rfl | hys
        · exact Nat.le_refl _
        · have hfalse := heaviestUncovered_none M w thresh S ys hrec z hys
          rw [hfalse] at hzu; cases hzu
      | some best =>
        rw [hrec] at h
        dsimp only at h
        rcases ih best hrec with ⟨hb_mem, hb_unc, hb_max⟩
        cases hcmp : Nat.decLt (w best) (w y) with
        | isTrue hlt =>
          rw [hcmp] at h
          dsimp only at h
          injection h with hyu
          subst hyu
          refine ⟨List.Mem.head _, hu, ?_⟩
          intro z hz hzu
          rcases List.mem_cons.mp hz with rfl | hys
          · exact Nat.le_refl _
          · exact Nat.le_trans (hb_max z hys hzu) (Nat.le_of_lt hlt)
        | isFalse hge =>
          rw [hcmp] at h
          dsimp only at h
          injection h with hbu
          subst hbu
          refine ⟨List.Mem.tail _ hb_mem, hb_unc, ?_⟩
          intro z hz hzu
          rcases List.mem_cons.mp hz with rfl | hys
          · exact Nat.le_of_not_lt hge
          · exact hb_max z hys hzu

/-- Executable Plesnik weighted `k`-center threshold selector: runs up to `k` rounds,
    each round adding the heaviest uncovered point (weight * dist > thresh). -/
def plesnikStep {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat) (thresh : Nat)
    (pts : List (Fin n)) (S : List (Fin n)) : List (Fin n) :=
  match heaviestUncovered M w thresh S pts with
  | none => S
  | some u => u :: S

def plesnikRun {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat) (thresh : Nat)
    (pts : List (Fin n)) : Nat → List (Fin n)
  | 0 => []
  | k + 1 => plesnikStep M w thresh pts (plesnikRun M w thresh pts k)

theorem plesnikRun_length_le {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat) (thresh : Nat)
    (pts : List (Fin n)) (k : Nat) :
    (plesnikRun M w thresh pts k).length ≤ k := by
  induction k with
  | zero => exact Nat.le_refl 0
  | succ k ih =>
    unfold plesnikRun plesnikStep
    cases heaviestUncovered M w thresh (plesnikRun M w thresh pts k) pts with
    | none => exact Nat.le_trans ih (Nat.le_succ k)
    | some _ => exact Nat.succ_le_succ ih

/-- Uncoveredness is monotone backward: adding centers can only shrink distances, so if `z`
    is uncovered after adding centers `u :: S`, it was already uncovered under `S`. -/
theorem isUncovered_of_cons {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat) (thresh : Nat)
    (u : Fin n) (S : List (Fin n)) (z : Fin n)
    (h : isUncovered M w thresh (u :: S) z = true) :
    isUncovered M w thresh S z = true := by
  cases S with
  | nil => rfl
  | cons c0 cs =>
    unfold isUncovered at h ⊢
    have hgt : thresh < w z * distToSet M u (c0 :: cs) z := of_decide_eq_true h
    -- Note: `distToSet M u (c0 :: cs) z ≤ distToSet M c0 cs z`
    have hle_set : distToSet M u (c0 :: cs) z ≤ distToSet M c0 cs z := by
      -- Induct on cs to show `distToSet M u (c0 :: cs) z = min (M.d z c0) (distToSet M u cs z)`
      -- Actually prove a clean helper: for any `c ∈ c0 :: cs`, `distToSet M u (c0 :: cs) z ≤ M.d z c`!
      -- Wait: `distToSet M c0 cs z` is attained by some `c ∈ c0 :: cs`.
      -- Let's show `∀ c ∈ c0 :: cs, distToSet M u (c0 :: cs) z ≤ M.d z c` directly:
      have hatt : ∀ c0' cs', ∃ c, c ∈ c0' :: cs' ∧ distToSet M c0' cs' z = M.d z c := by
        intro c0' cs'
        induction cs' with
        | nil => exact ⟨c0', List.Mem.head _, rfl⟩
        | cons a rest ih' =>
          unfold distToSet
          cases Nat.decLe (M.d z a) (distToSet M c0' rest z) with
          | isTrue hle => exact ⟨a, List.Mem.tail _ (List.Mem.head _), Nat.min_eq_left hle⟩
          | isFalse hgt' =>
            rcases ih' with ⟨c, hm, he⟩
            have hm' : c ∈ c0' :: a :: rest := by
              cases hm with
              | head => exact List.Mem.head _
              | tail _ hr => exact List.Mem.tail _ (List.Mem.tail _ hr)
            exact ⟨c, hm', by rw [Nat.min_eq_right (Nat.le_of_lt (Nat.lt_of_not_ge hgt')), he]⟩
      rcases hatt c0 cs with ⟨c, hcmem, hceq⟩
      rw [hceq]
      exact distToSet_le_mem M u (c0 :: cs) z c (List.Mem.tail _ hcmem)
    have hmul : w z * distToSet M u (c0 :: cs) z ≤ w z * distToSet M c0 cs z :=
      Nat.mul_le_mul_left (w z) hle_set
    exact decide_eq_true (Nat.lt_of_lt_of_le hgt hmul)

/-- Valid Plesnik trace invariant: every head `u` added onto `prev` is the heaviest uncovered
    point in `pts` w.r.t. `prev`. -/
inductive IsPlesnikTrace {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat) (thresh : Nat)
    (pts : List (Fin n)) : List (Fin n) → Prop where
  | nil : IsPlesnikTrace M w thresh pts []
  | cons (u : Fin n) (prev : List (Fin n))
      (hprev : IsPlesnikTrace M w thresh pts prev)
      (hmem : u ∈ pts)
      (hunc : isUncovered M w thresh prev u = true)
      (hmax : ∀ z : Fin n, z ∈ pts → isUncovered M w thresh prev z = true → w z ≤ w u) :
      IsPlesnikTrace M w thresh pts (u :: prev)

theorem plesnikRun_isTrace {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat) (thresh : Nat)
    (pts : List (Fin n)) (k : Nat) :
    IsPlesnikTrace M w thresh pts (plesnikRun M w thresh pts k) := by
  induction k with
  | zero => exact IsPlesnikTrace.nil
  | succ k ih =>
    unfold plesnikRun plesnikStep
    cases hfind : heaviestUncovered M w thresh (plesnikRun M w thresh pts k) pts with
    | none => exact ih
    | some u =>
      rcases heaviestUncovered_some M w thresh _ pts u hfind with ⟨hmem, hunc, hmax⟩
      exact IsPlesnikTrace.cons u _ ih hmem hunc hmax

/-- In any Plesnik trace `S`, if `i < j` (so `S[i]` was added LATER than `S[j]`), then:
    1. `w S[i] ≤ w S[j]` (non-increasing weights along addition order), AND
    2. `thresh < w S[i] * M.d S[i] S[j]` (weighted separation exceeds `thresh`). -/
theorem plesnik_trace_pairwise {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat) (thresh : Nat)
    (pts : List (Fin n)) :
    ∀ (S : List (Fin n)), IsPlesnikTrace M w thresh pts S →
      (∀ z : Fin n, z ∈ S → z ∈ pts) ∧
      (∀ (i j : Nat) (hi : i < S.length) (hj : j < S.length), i < j →
        w S[i] ≤ w S[j] ∧ thresh < w S[i] * M.d S[i] S[j]) := by
  intro S htr
  induction htr with
  | nil =>
    exact ⟨(fun _ h => by cases h), (fun _ _ hi _ _ => by cases hi)⟩
  | cons u prev hprev hmem hunc hmax ih =>
    rcases ih with ⟨hsub, hpair⟩
    -- Prove a helper: for any `z` uncovered under `prev`, `z` was uncovered at every earlier suffix
    -- and therefore `w z ≤ w c` and `thresh < w z * M.d z c` for every `c ∈ prev`!
    have hhead : ∀ (prev' : List (Fin n)), IsPlesnikTrace M w thresh pts prev' →
        ∀ (z : Fin n), z ∈ pts → isUncovered M w thresh prev' z = true →
        ∀ c : Fin n, c ∈ prev' → w z ≤ w c ∧ thresh < w z * M.d z c := by
      intro prev' htr'
      induction htr' with
      | nil => intro _ _ _ _ hc; cases hc
      | cons v rest _ _ _ hvmax ih' =>
        intro z hz hzu c hc
        rcases List.mem_cons.mp hc with heq | hrest
        · rw [heq]
          have hz_rest : isUncovered M w thresh rest z = true :=
            isUncovered_of_cons M w thresh v rest z hzu
          have hle_w : w z ≤ w v := hvmax z hz hz_rest
          have hgt_d : thresh < w z * distToSet M v rest z := by
            unfold isUncovered at hzu
            exact of_decide_eq_true hzu
          have hle_dv : distToSet M v rest z ≤ M.d z v :=
            distToSet_le_mem M v rest z v (List.Mem.head _)
          exact ⟨hle_w, Nat.lt_of_lt_of_le hgt_d (Nat.mul_le_mul_left (w z) hle_dv)⟩
        · exact ih' z hz (isUncovered_of_cons M w thresh v rest z hzu) c hrest
    refine ⟨?_, ?_⟩
    · intro z hz
      rcases List.mem_cons.mp hz with rfl | hr
      · exact hmem
      · exact hsub z hr
    · intro i j hi hj hij
      cases i with
      | zero =>
        cases j with
        | zero => exact False.elim (Nat.lt_irrefl 0 hij)
        | succ j' =>
          have hj' : j' < prev.length := Nat.lt_of_succ_lt_succ hj
          exact hhead prev hprev u hmem hunc prev[j'] (List.getElem_mem hj')
      | succ i' =>
        cases j with
        | zero => exact False.elim (Nat.not_lt_zero _ hij)
        | succ j' =>
          have hi' : i' < prev.length := Nat.lt_of_succ_lt_succ hi
          have hj' : j' < prev.length := Nat.lt_of_succ_lt_succ hj
          exact hpair i' j' hi' hj' (Nat.lt_of_succ_lt_succ hij)

/-- Constructive nearest-center index lookup in `o0 :: os`. -/
def nearestCenterIdx {n : Nat} (M : FinMetricSpace n) (o0 : Fin n) :
    (os : List (Fin n)) → (x : Fin n) →
    { idx : Fin (os.length + 1) //
      distToSet M o0 os x = M.d x ((o0 :: os)[idx.val]'(idx.isLt)) }
  | [], _ => ⟨⟨0, Nat.zero_lt_succ 0⟩, rfl⟩
  | a :: rest, x =>
    match Nat.decLe (M.d x a) (distToSet M o0 rest x) with
    | isTrue hle =>
      ⟨⟨1, Nat.succ_lt_succ (Nat.zero_lt_succ rest.length)⟩, by
        unfold distToSet; rw [Nat.min_eq_left hle]; rfl⟩
    | isFalse hgt =>
      let ⟨idx, heq⟩ := nearestCenterIdx M o0 rest x
      have hmin : min (M.d x a) (distToSet M o0 rest x) = distToSet M o0 rest x :=
        Nat.min_eq_right (Nat.le_of_lt (Nat.lt_of_not_ge hgt))
      match idx with
      | ⟨0, _⟩ => ⟨⟨0, Nat.zero_lt_succ (rest.length + 1)⟩, by unfold distToSet; rw [hmin]; exact heq⟩
      | ⟨m + 1, hlt⟩ => ⟨⟨m + 2, Nat.succ_lt_succ hlt⟩, by unfold distToSet; rw [hmin]; exact heq⟩

/-- **Key Impossibility Lemma**: No Plesnik trace at threshold `2 * r` can have length `k + 1`
    if there exists ANY `k`-center set `o0 :: os` (`os.length + 1 = k`) covering `pts`
    within weighted radius `≤ r`. -/
theorem plesnik_trace_length_bound {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat)
    (r : Nat) (pts : List (Fin n))
    (o0 : Fin n) (os : List (Fin n))
    (hopt : ∀ x : Fin n, x ∈ pts → w x * distToSet M o0 os x ≤ r)
    (S : List (Fin n)) (htr : IsPlesnikTrace M w (2 * r) pts S) :
    S.length ≤ os.length + 1 := by
  cases Nat.decLe S.length (os.length + 1) with
  | isTrue hle => exact hle
  | isFalse hgt =>
    -- S has at least `k + 1 = os.length + 2` points -> apply pigeonhole to first `os.length + 2`!
    have hge : os.length + 2 ≤ S.length := Nat.lt_of_not_ge hgt
    rcases plesnik_trace_pairwise M w (2 * r) pts S htr with ⟨hsub, hpair⟩
    let k := os.length + 1
    let pAt : Fin (k + 1) → Fin n := fun t => S[t.val]'(Nat.lt_of_lt_of_le t.isLt hge)
    let assignAux : (t : Fin (k + 1)) →
        { idx : Fin k // distToSet M o0 os (pAt t) = M.d (pAt t) ((o0 :: os)[idx.val]'(idx.isLt)) } :=
      fun t => nearestCenterIdx M o0 os (pAt t)
    let assign : Fin (k + 1) → Fin k := fun t => (assignAux t).val
    rcases fin_pigeonhole assign with ⟨i, j, hij, hcol⟩
    have hi_lt : i.val < S.length := Nat.lt_of_lt_of_le i.isLt hge
    have hj_lt : j.val < S.length := Nat.lt_of_lt_of_le j.isLt hge
    rcases hpair i.val j.val hi_lt hj_lt hij with ⟨hw_le, hsep⟩
    have hpi_mem : pAt i ∈ pts := hsub _ (List.getElem_mem hi_lt)
    have hpj_mem : pAt j ∈ pts := hsub _ (List.getElem_mem hj_lt)
    let optCenter := (o0 :: os)[(assignAux i).val.val]'((assignAux i).val.isLt)
    have hval_eq : (assignAux j).val.val = (assignAux i).val.val := (congrArg Fin.val hcol).symm
    have hcenter_eq :
        (o0 :: os)[(assignAux j).val.val]'((assignAux j).val.isLt) = optCenter := by
      simp only [optCenter, hval_eq]
    have hwi : w (pAt i) * M.d (pAt i) optCenter ≤ r := by
      rw [← (assignAux i).property]
      exact hopt (pAt i) hpi_mem
    have hwj : w (pAt j) * M.d (pAt j) optCenter ≤ r := by
      rw [← hcenter_eq, ← (assignAux j).property]
      exact hopt (pAt j) hpj_mem
    have htri : M.d (pAt i) (pAt j) ≤ M.d (pAt i) optCenter + M.d (pAt j) optCenter := by
      rw [← M.d_symm optCenter (pAt j)]
      exact M.d_tri (pAt i) optCenter (pAt j)
    have hmul_tri : w (pAt i) * M.d (pAt i) (pAt j) ≤
        w (pAt i) * M.d (pAt i) optCenter + w (pAt i) * M.d (pAt j) optCenter := by
      rw [← Nat.mul_add]
      exact Nat.mul_le_mul_left (w (pAt i)) htri
    have hmul_w : w (pAt i) * M.d (pAt j) optCenter ≤ w (pAt j) * M.d (pAt j) optCenter :=
      Nat.mul_le_mul_right (M.d (pAt j) optCenter) hw_le
    have hbound : w (pAt i) * M.d (pAt i) (pAt j) ≤ 2 * r := by
      have hsum := Nat.add_le_add hwi (Nat.le_trans hmul_w hwj)
      rw [Nat.two_mul]
      exact Nat.le_trans hmul_tri hsum
    exact False.elim (Nat.not_lt_of_ge hbound hsep)

/-- **Theorem T2b (Weighted Metric k-Center 2-Approximation — Plesnik Algorithm).**
    Suppose there exists ANY `k`-center set `o0 :: os` (`k = os.length + 1`) covering `pts`
    within weighted radius `r` (`∀ x ∈ pts, w x * d(x, o0::os) ≤ r`).
    Then running executable `plesnikRun M w (2 * r) pts k` produces a set `S` of at most `k`
    centers such that EVERY point `x ∈ pts` is covered within weighted radius `≤ 2 * r`! -/
theorem plesnik_weighted_two_approx {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat)
    (r : Nat) (pts : List (Fin n)) (o0 : Fin n) (os : List (Fin n))
    (hopt : ∀ x : Fin n, x ∈ pts → w x * distToSet M o0 os x ≤ r) :
    let k := os.length + 1
    let S := plesnikRun M w (2 * r) pts k
    S.length ≤ k ∧
    ∀ x : Fin n, x ∈ pts → isUncovered M w (2 * r) S x = false := by
  intro k S
  refine ⟨plesnikRun_length_le M w (2 * r) pts k, ?_⟩
  -- Suppose some point remained uncovered after k steps; then `heaviestUncovered` would return
  -- `some u`, which would yield a Plesnik trace of length `S.length + 1`!
  -- Wait: if `S` stopped early (`S.length < k`), then at the stopping step `heaviestUncovered`
  -- was already `none` and `S` stayed fixed, so `heaviestUncovered ... S pts = none`!
  -- Prove by a tiny induction that `S.length < k ∨ heaviestUncovered ... S pts = none`:
  have hnone : heaviestUncovered M w (2 * r) S pts = none := by
    cases hfind : heaviestUncovered M w (2 * r) S pts with
    | none => rfl
    | some u =>
      -- If `S` has length `< k`, wait: if `heaviestUncovered` is `some u` on `plesnikRun ... k`,
      -- then at EVERY earlier step `t < k`, `heaviestUncovered` could not have been `none`
      -- (because `plesnikStep` is a fixed point once `heaviestUncovered = none`!).
      -- Therefore `S.length = k`, so `u :: S` is a valid Plesnik trace of length `k + 1`!
      have hlen_eq : ∀ m, heaviestUncovered M w (2 * r) (plesnikRun M w (2 * r) pts m) pts ≠ none →
          (plesnikRun M w (2 * r) pts m).length = m := by
        intro m
        induction m with
        | zero => intro _; rfl
        | succ m' ihm =>
          intro hne
          unfold plesnikRun plesnikStep at hne ⊢
          cases hf : heaviestUncovered M w (2 * r) (plesnikRun M w (2 * r) pts m') pts with
          | none =>
            rw [hf] at hne
            exact False.elim (hne hf)
          | some v =>
            have hprev_ne : heaviestUncovered M w (2 * r) (plesnikRun M w (2 * r) pts m') pts ≠ none := by
              rw [hf]; intro hbad; cases hbad
            exact congrArg Nat.succ (ihm hprev_ne)
      have hS_len : S.length = k := hlen_eq k (by rw [hfind]; intro hbad; cases hbad)
      rcases heaviestUncovered_some M w (2 * r) S pts u hfind with ⟨hmem, hunc, hmax⟩
      have htr_ext : IsPlesnikTrace M w (2 * r) pts (u :: S) :=
        IsPlesnikTrace.cons u S (plesnikRun_isTrace M w (2 * r) pts k) hmem hunc hmax
      have hbound := plesnik_trace_length_bound M w r pts o0 os hopt (u :: S) htr_ext
      have hbad : k + 1 ≤ k := by
        rw [List.length_cons, hS_len] at hbound
        exact hbound
      exact False.elim (Nat.not_succ_le_self k hbad)
  exact heaviestUncovered_none M w (2 * r) S pts hnone

/-! ### Axiom Audit -/
#print axioms supportGated_zero_trash
#print axioms antiTrash_dominance
#print axioms plesnik_weighted_two_approx

end CoverTTC.SupportGateDominance
