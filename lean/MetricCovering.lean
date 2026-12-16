/-
  MetricCovering.lean — Pillar I (T1) of Cover-TTC
  Pure Init-only Lean 4.37.0 formalization (0 Mathlib, 0 sorryAx, 0 native_decide,
  0 grind, 0 Classical.choice; #print axioms ⊆ {propext, Quot.sound}).

  Proves:
  1. Constructive Pigeonhole Principle on `Fin (k + 1) → Fin k`.
  2. Exact finite metric space `(d_self, d_symm, d_tri)` and distance-to-center-set
     monotonicity & attainment lemmas.
  3. Executable Gonzalez farthest-point packing (`gonzalezExtra`) and exact
     2-approximation theorem: `coveringRadius (gonzalezExtra ...) ≤ 2 * coveringRadius opt`.
  4. Deterministic Basin-Hit Guarantee: if `coveringRadius S ≤ r0` and `zStar ∈ pts`,
     then `∃ c ∈ S, M.d c zStar ≤ r0`.
  5. Exact sharpness witness achieving equality `coveringRadius = 2 * optRadius`.
-/

namespace CoverTTC.MetricCovering

/-- A finite metric space on `Fin n` with exact `Nat`-valued distances.
    Any rational-valued finite metric space scales to `Nat` by clearing denominators. -/
structure FinMetricSpace (n : Nat) where
  d : Fin n → Fin n → Nat
  d_self : ∀ x, d x x = 0
  d_symm : ∀ x y, d x y = d y x
  d_tri : ∀ x y z, d x z ≤ d x y + d y z

/-! ### Part 1: Constructive Pigeonhole Principle (`0` Classical.choice) -/

/-- Check whether `v` appears in the image of `f : Fin m → Fin k`. -/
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
      rw [hEq] at h
      injection h with hi
      rw [← hi]
      exact Fin.ext hval
    | isFalse _ =>
      rw [hEq] at h
      cases hRec : findPreimage (fun j : Fin m => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) v with
      | none =>
        rw [hRec] at h
        cases h
      | some j =>
        rw [hRec] at h
        injection h with hi
        rw [← hi]
        exact ih (fun j : Fin m => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) j hRec

theorem findPreimage_none {m k : Nat} (f : Fin m → Fin k) (v : Fin k)
    (h : findPreimage f v = none) : ∀ i : Fin m, (f i).val ≠ v.val := by
  induction m with
  | zero =>
    intro i
    exact Fin.elim0 i
  | succ m ih =>
    intro i
    unfold findPreimage at h
    cases hEq : Nat.decEq (f ⟨m, Nat.lt_succ_self m⟩).val v.val with
    | isTrue _ =>
      rw [hEq] at h
      cases h
    | isFalse hne =>
      rw [hEq] at h
      cases hRec : findPreimage (fun j : Fin m => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) v with
      | some j =>
        rw [hRec] at h
        cases h
      | none =>
        cases Nat.decEq i.val m with
        | isTrue heq =>
          have hi : i = ⟨m, Nat.lt_succ_self m⟩ := Fin.ext heq
          rw [hi]
          exact hne
        | isFalse hne_i =>
          have hlt : i.val < m := Nat.lt_of_le_of_ne (Nat.le_of_lt_succ i.isLt) hne_i
          exact ih (fun j : Fin m => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) hRec ⟨i.val, hlt⟩

/-- Punch out a skipped value `v : Fin (k + 1)` from `Fin (k + 1)` into `Fin k`. -/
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
    | isTrue hlt_y =>
      rw [hyv] at hval
      exact Fin.ext hval
    | isFalse hge_y =>
      rw [hyv] at hval
      have hgt_y : v.val < y.val :=
        Nat.lt_of_le_of_ne (Nat.le_of_not_lt hge_y) (fun he => hy he.symm)
      have hv_le : v.val ≤ y.val - 1 := Nat.le_sub_one_of_lt hgt_y
      have hx_lt_v : x.val < v.val := hlt_x
      have hx_ge_v : v.val ≤ x.val := by rw [hval]; exact hv_le
      exact False.elim (Nat.not_lt_of_ge hx_ge_v hx_lt_v)
  | isFalse hge_x =>
    rw [hxv] at hval
    cases hyv : Nat.decLt y.val v.val with
    | isTrue hlt_y =>
      rw [hyv] at hval
      have hgt_x : v.val < x.val :=
        Nat.lt_of_le_of_ne (Nat.le_of_not_lt hge_x) (fun he => hx he.symm)
      have hv_le : v.val ≤ x.val - 1 := Nat.le_sub_one_of_lt hgt_x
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
      have hxy : x.val = y.val := by
        dsimp only at hval
        have h1 : x.val - 1 + 1 = x.val := Nat.sub_add_cancel hpx
        have h2 : y.val - 1 + 1 = y.val := Nat.sub_add_cancel hpy
        rw [← h1, ← h2, hval]
      exact Fin.ext hxy

/-- Constructive Pigeonhole Principle: any map `Fin (k + 1) → Fin k` has two strictly
    ordered colliding indices `i < j` with `f i = f j`. -/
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

/-! ### Part 2: Distance to Nonempty Center Sets & Covering Radius -/

/-- Distance from point `x` to a nonempty center set `(c0 :: cs)`. -/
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
    | head =>
      exact Nat.le_trans (Nat.min_le_right _ _) (ih (List.Mem.head _))
    | tail _ h1 =>
      cases h1 with
      | head => exact Nat.min_le_left _ _
      | tail _ hrest =>
        exact Nat.le_trans (Nat.min_le_right _ _) (ih (List.Mem.tail _ hrest))

theorem distToSet_attained {n : Nat} (M : FinMetricSpace n) (c0 : Fin n) (cs : List (Fin n))
    (x : Fin n) : ∃ c : Fin n, c ∈ c0 :: cs ∧ distToSet M c0 cs x = M.d x c := by
  induction cs with
  | nil =>
    exact ⟨c0, List.Mem.head _, rfl⟩
  | cons a rest ih =>
    unfold distToSet
    cases Nat.decLe (M.d x a) (distToSet M c0 rest x) with
    | isTrue hle =>
      have hmin : min (M.d x a) (distToSet M c0 rest x) = M.d x a := Nat.min_eq_left hle
      exact ⟨a, List.Mem.tail _ (List.Mem.head _), hmin⟩
    | isFalse hgt =>
      have hle : distToSet M c0 rest x ≤ M.d x a := Nat.le_of_lt (Nat.lt_of_not_ge hgt)
      have hmin : min (M.d x a) (distToSet M c0 rest x) = distToSet M c0 rest x := Nat.min_eq_right hle
      rcases ih with ⟨c, hmem, heq⟩
      have hmem' : c ∈ c0 :: a :: rest := by
        cases hmem with
        | head => exact List.Mem.head _
        | tail _ hr => exact List.Mem.tail _ (List.Mem.tail _ hr)
      exact ⟨c, hmem', by rw [hmin, heq]⟩

theorem distToSet_cons_le {n : Nat} (M : FinMetricSpace n) (c0 a : Fin n) (cs : List (Fin n))
    (x : Fin n) : distToSet M c0 (a :: cs) x ≤ distToSet M c0 cs x :=
  Nat.min_le_right _ _

/-- Covering radius of nonempty center set `(c0 :: cs)` over point pool `pts`. -/
def coveringRadius {n : Nat} (M : FinMetricSpace n) (c0 : Fin n) (cs : List (Fin n)) :
    List (Fin n) → Nat
  | [] => 0
  | x :: xs => max (distToSet M c0 cs x) (coveringRadius M c0 cs xs)

theorem distToSet_le_coveringRadius {n : Nat} (M : FinMetricSpace n) (c0 : Fin n)
    (cs pts : List (Fin n)) (x : Fin n) (hx : x ∈ pts) :
    distToSet M c0 cs x ≤ coveringRadius M c0 cs pts := by
  induction pts with
  | nil => cases hx
  | cons y ys ih =>
    unfold coveringRadius
    cases hx with
    | head => exact Nat.le_max_left _ _
    | tail _ hys => exact Nat.le_trans (ih hys) (Nat.le_max_right _ _)

theorem coveringRadius_le_of_forall {n : Nat} (M : FinMetricSpace n) (c0 : Fin n)
    (cs pts : List (Fin n)) (r : Nat)
    (h : ∀ x : Fin n, x ∈ pts → distToSet M c0 cs x ≤ r) :
    coveringRadius M c0 cs pts ≤ r := by
  induction pts with
  | nil => exact Nat.zero_le r
  | cons y ys ih =>
    unfold coveringRadius
    have hy : distToSet M c0 cs y ≤ r := h y (List.Mem.head _)
    have hys : coveringRadius M c0 cs ys ≤ r :=
      ih (fun x hx => h x (List.Mem.tail _ hx))
    exact Nat.max_le.mpr ⟨hy, hys⟩

/-! ### Part 3: Executable Gonzalez Farthest-Point Packing & Exact 2-Approximation (T1) -/

/-- Deterministic farthest-point argmax over a nonempty list `p0 :: ps`. -/
def argmaxDistAux {n : Nat} (M : FinMetricSpace n) (c0 : Fin n) (cs : List (Fin n))
    (best : Fin n) : List (Fin n) → Fin n
  | [] => best
  | y :: ys =>
    match Nat.decLt (distToSet M c0 cs best) (distToSet M c0 cs y) with
    | isTrue _ => argmaxDistAux M c0 cs y ys
    | isFalse _ => argmaxDistAux M c0 cs best ys

def argmaxDist {n : Nat} (M : FinMetricSpace n) (c0 : Fin n) (cs : List (Fin n))
    (p0 : Fin n) (ps : List (Fin n)) : Fin n :=
  argmaxDistAux M c0 cs p0 ps

theorem argmaxDistAux_mem {n : Nat} (M : FinMetricSpace n) (c0 : Fin n) (cs : List (Fin n))
    (best : Fin n) (ys : List (Fin n)) :
    argmaxDistAux M c0 cs best ys ∈ best :: ys := by
  induction ys generalizing best with
  | nil => exact List.Mem.head _
  | cons y ys ih =>
    unfold argmaxDistAux
    cases hcmp : Nat.decLt (distToSet M c0 cs best) (distToSet M c0 cs y) with
    | isTrue _ =>
      exact List.Mem.tail _ (ih y)
    | isFalse _ =>
      have hmem := ih best
      rcases List.mem_cons.mp hmem with hhead | hr
      · rw [hhead]; exact List.Mem.head _
      · exact List.Mem.tail _ (List.Mem.tail _ hr)

theorem argmaxDistAux_ge {n : Nat} (M : FinMetricSpace n) (c0 : Fin n) (cs : List (Fin n))
    (best : Fin n) (ys : List (Fin n)) :
    distToSet M c0 cs best ≤ distToSet M c0 cs (argmaxDistAux M c0 cs best ys) ∧
    ∀ z : Fin n, z ∈ ys → distToSet M c0 cs z ≤ distToSet M c0 cs (argmaxDistAux M c0 cs best ys) := by
  induction ys generalizing best with
  | nil =>
    exact ⟨Nat.le_refl _, fun _ hz => nomatch hz⟩
  | cons y ys ih =>
    unfold argmaxDistAux
    cases hcmp : Nat.decLt (distToSet M c0 cs best) (distToSet M c0 cs y) with
    | isTrue hlt =>
      rcases ih y with ⟨hy_le, hys_le⟩
      refine ⟨Nat.le_trans (Nat.le_of_lt hlt) hy_le, ?_⟩
      intro z hz
      cases hz with
      | head => exact hy_le
      | tail _ hz' => exact hys_le z hz'
    | isFalse hge =>
      rcases ih best with ⟨hb_le, hys_le⟩
      refine ⟨hb_le, ?_⟩
      intro z hz
      cases hz with
      | head => exact Nat.le_trans (Nat.le_of_not_lt hge) hb_le
      | tail _ hz' => exact hys_le z hz'

theorem argmaxDist_mem {n : Nat} (M : FinMetricSpace n) (c0 : Fin n) (cs : List (Fin n))
    (p0 : Fin n) (ps : List (Fin n)) :
    argmaxDist M c0 cs p0 ps ∈ p0 :: ps :=
  argmaxDistAux_mem M c0 cs p0 ps

theorem argmaxDist_attains_coveringRadius {n : Nat} (M : FinMetricSpace n) (c0 : Fin n)
    (cs : List (Fin n)) (p0 : Fin n) (ps : List (Fin n)) :
    distToSet M c0 cs (argmaxDist M c0 cs p0 ps) = coveringRadius M c0 cs (p0 :: ps) := by
  have hmem := argmaxDist_mem M c0 cs p0 ps
  have hle1 : distToSet M c0 cs (argmaxDist M c0 cs p0 ps) ≤ coveringRadius M c0 cs (p0 :: ps) :=
    distToSet_le_coveringRadius M c0 cs (p0 :: ps) _ hmem
  rcases argmaxDistAux_ge M c0 cs p0 ps with ⟨hp0, hps⟩
  have hle2 : coveringRadius M c0 cs (p0 :: ps) ≤ distToSet M c0 cs (argmaxDist M c0 cs p0 ps) := by
    apply coveringRadius_le_of_forall
    intro z hz
    cases hz with
    | head => exact hp0
    | tail _ hz' => exact hps z hz'
  exact Nat.le_antisymm hle1 hle2

/-- Executable Gonzalez algorithm: starts with initial center `c0` and appends `steps`
    greedy farthest points (so the full center set `c0 :: gonzalezExtra ...` has size `steps + 1`). -/
def gonzalezExtra {n : Nat} (M : FinMetricSpace n) (p0 : Fin n) (ps : List (Fin n))
    (c0 : Fin n) : Nat → List (Fin n)
  | 0 => []
  | steps + 1 =>
    let prev := gonzalezExtra M p0 ps c0 steps
    let nxt := argmaxDist M c0 prev p0 ps
    nxt :: prev

theorem gonzalezExtra_length {n : Nat} (M : FinMetricSpace n) (p0 : Fin n) (ps : List (Fin n))
    (c0 : Fin n) (steps : Nat) :
    (gonzalezExtra M p0 ps c0 steps).length = steps := by
  induction steps with
  | zero => rfl
  | succ s ih =>
    unfold gonzalezExtra
    exact congrArg Nat.succ ih

/-- Predicate capturing a valid Gonzalez greedy trace `cs` (with base center `c0`). -/
inductive IsGonzalezTrace {n : Nat} (M : FinMetricSpace n) (p0 : Fin n) (ps : List (Fin n))
    (c0 : Fin n) : List (Fin n) → Prop where
  | base : IsGonzalezTrace M p0 ps c0 []
  | step (prev : List (Fin n)) (nxt : Fin n)
      (hprev : IsGonzalezTrace M p0 ps c0 prev)
      (hmem : nxt ∈ p0 :: ps)
      (hmax : ∀ z : Fin n, z ∈ p0 :: ps → distToSet M c0 prev z ≤ distToSet M c0 prev nxt) :
      IsGonzalezTrace M p0 ps c0 (nxt :: prev)

theorem gonzalezExtra_isTrace {n : Nat} (M : FinMetricSpace n) (p0 : Fin n) (ps : List (Fin n))
    (c0 : Fin n) (steps : Nat) :
    IsGonzalezTrace M p0 ps c0 (gonzalezExtra M p0 ps c0 steps) := by
  induction steps with
  | zero => exact IsGonzalezTrace.base
  | succ s ih =>
    unfold gonzalezExtra
    apply IsGonzalezTrace.step _ _ ih (argmaxDist_mem M c0 _ p0 ps)
    intro z hz
    rcases argmaxDistAux_ge M c0 (gonzalezExtra M p0 ps c0 s) p0 ps with ⟨hp0, hps⟩
    cases hz with
    | head => exact hp0
    | tail _ hz' => exact hps z hz'

theorem trace_subset_pool {n : Nat} (M : FinMetricSpace n) (p0 : Fin n) (ps : List (Fin n))
    (c0 : Fin n) (cs : List (Fin n)) (htr : IsGonzalezTrace M p0 ps c0 cs) :
    ∀ x : Fin n, x ∈ cs → x ∈ p0 :: ps := by
  induction htr with
  | base => intro _ hx; cases hx
  | step _ _ _ hy _ ih =>
    intro x hx
    cases hx with
    | head => exact hy
    | tail _ hx' => exact ih x hx'

theorem mem_append_singleton_to_cons {α : Type} (c0 x : α) (cs : List α)
    (h : x ∈ cs ++ [c0]) : x ∈ c0 :: cs := by
  induction cs with
  | nil =>
    cases h with
    | head => exact List.Mem.head _
    | tail _ h0 => cases h0
  | cons a rest ih =>
    cases h with
    | head => exact List.Mem.tail _ (List.Mem.head _)
    | tail _ hr =>
      cases ih hr with
      | head => exact List.Mem.head _
      | tail _ hr2 => exact List.Mem.tail _ (List.Mem.tail _ hr2)

/-- Key separation lemma: in any Gonzalez trace `cs`, every element at index `i < j` in
    `cs ++ [c0]` satisfies `coveringRadius M c0 cs (p0 :: ps) ≤ M.d (cs ++ [c0])[i] (cs ++ [c0])[j]`. -/
theorem pairwise_sep_list {n : Nat} (M : FinMetricSpace n) (p0 : Fin n) (ps : List (Fin n))
    (c0 : Fin n) :
    ∀ (cs : List (Fin n)), IsGonzalezTrace M p0 ps c0 cs →
      ∀ (i j : Nat) (hi : i < (cs ++ [c0]).length) (hj : j < (cs ++ [c0]).length),
        i < j →
        coveringRadius M c0 cs (p0 :: ps) ≤
          M.d ((cs ++ [c0])[i]) ((cs ++ [c0])[j]) := by
  intro cs htrace
  induction htrace with
  | base =>
    intro i j hi hj hij
    have hi0 : i < 1 := hi
    have hj0 : j < 1 := hj
    have : i = 0 := Nat.lt_one_iff.mp hi0
    have : j = 0 := Nat.lt_one_iff.mp hj0
    subst ‹i = 0›; subst ‹j = 0›
    exact False.elim (Nat.lt_irrefl 0 hij)
  | step prev nxt _ _ hmax ih =>
    intro i j hi hj hij
    have hrad_mono : coveringRadius M c0 (nxt :: prev) (p0 :: ps) ≤
        coveringRadius M c0 prev (p0 :: ps) := by
      apply coveringRadius_le_of_forall
      intro z hz
      exact Nat.le_trans (distToSet_cons_le M c0 nxt prev z)
        (distToSet_le_coveringRadius M c0 prev (p0 :: ps) z hz)
    have hrad_le_nxt : coveringRadius M c0 prev (p0 :: ps) ≤ distToSet M c0 prev nxt :=
      coveringRadius_le_of_forall M c0 prev (p0 :: ps) _ hmax
    cases i with
    | zero =>
      cases j with
      | zero => exact False.elim (Nat.lt_irrefl 0 hij)
      | succ j' =>
        have hj' : j' < (prev ++ [c0]).length := Nat.lt_of_succ_lt_succ hj
        have hmem_j : (prev ++ [c0])[j'] ∈ c0 :: prev :=
          mem_append_singleton_to_cons c0 _ prev (List.getElem_mem hj')
        have hdist : distToSet M c0 prev nxt ≤ M.d nxt ((prev ++ [c0])[j']) :=
          distToSet_le_mem M c0 prev nxt _ hmem_j
        exact Nat.le_trans hrad_mono (Nat.le_trans hrad_le_nxt hdist)
    | succ i' =>
      cases j with
      | zero => exact False.elim (Nat.not_lt_zero _ hij)
      | succ j' =>
        have hi' : i' < (prev ++ [c0]).length := Nat.lt_of_succ_lt_succ hi
        have hj' : j' < (prev ++ [c0]).length := Nat.lt_of_succ_lt_succ hj
        have hij' : i' < j' := Nat.lt_of_succ_lt_succ hij
        exact Nat.le_trans hrad_mono (ih i' j' hi' hj' hij')

/-- Constructive nearest-center index lookup in `o0 :: os` (no `Classical.choice`). -/
def nearestCenterIdx {n : Nat} (M : FinMetricSpace n) (o0 : Fin n) :
    (os : List (Fin n)) → (x : Fin n) →
    { idx : Fin (os.length + 1) //
      distToSet M o0 os x = M.d x ((o0 :: os)[idx.val]'(idx.isLt)) }
  | [], _ => ⟨⟨0, Nat.zero_lt_succ 0⟩, rfl⟩
  | a :: rest, x =>
    match Nat.decLe (M.d x a) (distToSet M o0 rest x) with
    | isTrue hle =>
      ⟨⟨1, Nat.succ_lt_succ (Nat.zero_lt_succ rest.length)⟩, by
        unfold distToSet
        rw [Nat.min_eq_left hle]
        rfl⟩
    | isFalse hgt =>
      let ⟨idx, heq⟩ := nearestCenterIdx M o0 rest x
      have hmin : min (M.d x a) (distToSet M o0 rest x) = distToSet M o0 rest x :=
        Nat.min_eq_right (Nat.le_of_lt (Nat.lt_of_not_ge hgt))
      match idx with
      | ⟨0, _⟩ =>
        ⟨⟨0, Nat.zero_lt_succ (rest.length + 1)⟩, by
          unfold distToSet
          rw [hmin]
          exact heq⟩
      | ⟨m + 1, hlt⟩ =>
        ⟨⟨m + 2, Nat.succ_lt_succ hlt⟩, by
          unfold distToSet
          rw [hmin]
          exact heq⟩

/-- **Theorem T1a (Gonzalez 2-Approximation for Finite Metric k-Center).**
    For any finite metric space `M`, nonempty point pool `p0 :: ps`, initial center `c0 ∈ p0 :: ps`,
    and budget `k = steps + 1`, the executable Gonzalez algorithm `gonzalezExtra M p0 ps c0 steps`
    produces `k` centers whose covering radius is at most `2 * coveringRadius M o0 os (p0 :: ps)`
    for EVERY `k`-center set `o0 :: os` (`os.length = steps`). -/
theorem gonzalez_two_approx {n : Nat} (M : FinMetricSpace n)
    (p0 : Fin n) (ps : List (Fin n)) (c0 : Fin n) (hc0 : c0 ∈ p0 :: ps)
    (steps : Nat) (o0 : Fin n) (os : List (Fin n)) (hos : os.length = steps) :
    coveringRadius M c0 (gonzalezExtra M p0 ps c0 steps) (p0 :: ps) ≤
      2 * coveringRadius M o0 os (p0 :: ps) := by
  let cs := gonzalezExtra M p0 ps c0 steps
  let nxt := argmaxDist M c0 cs p0 ps
  let P : List (Fin n) := nxt :: (cs ++ [c0])
  have hcs_len : cs.length = steps := gonzalezExtra_length M p0 ps c0 steps
  have htail_len : (cs ++ [c0]).length = steps + 1 := by
    rw [List.length_append, hcs_len]; rfl
  have hP_len : P.length = steps + 2 := by
    show (cs ++ [c0]).length + 1 = steps + 2
    rw [htail_len]
  have hcs_sub : ∀ x : Fin n, x ∈ cs → x ∈ p0 :: ps :=
    trace_subset_pool M p0 ps c0 cs (gonzalezExtra_isTrace M p0 ps c0 steps)
  have hP_sub : ∀ x : Fin n, x ∈ P → x ∈ p0 :: ps := by
    intro x hx
    rcases List.mem_cons.mp hx with hhead | htail
    · rw [hhead]; exact argmaxDist_mem M c0 cs p0 ps
    · rcases List.mem_cons.mp (mem_append_singleton_to_cons c0 x cs htail) with hc | hcs
      · rw [hc]; exact hc0
      · exact hcs_sub x hcs
  have hP_sep : ∀ (i j : Nat) (hi : i < P.length) (hj : j < P.length), i < j →
      coveringRadius M c0 cs (p0 :: ps) ≤ M.d P[i] P[j] := by
    intro i j hi hj hij
    cases i with
    | zero =>
      cases j with
      | zero => exact False.elim (Nat.lt_irrefl 0 hij)
      | succ j' =>
        have hj' : j' < (cs ++ [c0]).length := Nat.lt_of_succ_lt_succ hj
        have hmem_j : (cs ++ [c0])[j'] ∈ c0 :: cs :=
          mem_append_singleton_to_cons c0 _ cs (List.getElem_mem hj')
        rw [← argmaxDist_attains_coveringRadius M c0 cs p0 ps]
        exact distToSet_le_mem M c0 cs nxt _ hmem_j
    | succ i' =>
      cases j with
      | zero => exact False.elim (Nat.not_lt_zero _ hij)
      | succ j' =>
        have hi' : i' < (cs ++ [c0]).length := Nat.lt_of_succ_lt_succ hi
        have hj' : j' < (cs ++ [c0]).length := Nat.lt_of_succ_lt_succ hj
        exact pairwise_sep_list M p0 ps c0 cs (gonzalezExtra_isTrace M p0 ps c0 steps)
          i' j' hi' hj' (Nat.lt_of_succ_lt_succ hij)
  -- Constructive assignment `Fin (steps + 2) → Fin (steps + 1)`
  let pAt : Fin (steps + 2) → Fin n := fun t => P[t.val]'(hP_len.symm ▸ t.isLt)
  let assignAux : (t : Fin (steps + 2)) →
      { idx : Fin (os.length + 1) //
        distToSet M o0 os (pAt t) = M.d (pAt t) ((o0 :: os)[idx.val]'(idx.isLt)) } :=
    fun t => nearestCenterIdx M o0 os (pAt t)
  let assign : Fin (steps + 2) → Fin (steps + 1) :=
    fun t => ⟨(assignAux t).val.val, hos ▸ (assignAux t).val.isLt⟩
  rcases fin_pigeonhole assign with ⟨i, j, hij, hcol⟩
  have hpi_lt : i.val < P.length := hP_len.symm ▸ i.isLt
  have hpj_lt : j.val < P.length := hP_len.symm ▸ j.isLt
  have hpi_mem : pAt i ∈ p0 :: ps := hP_sub _ (List.getElem_mem hpi_lt)
  have hpj_mem : pAt j ∈ p0 :: ps := hP_sub _ (List.getElem_mem hpj_lt)
  let optCenter := (o0 :: os)[(assignAux i).val.val]'((assignAux i).val.isLt)
  have hval_eq : (assignAux j).val.val = (assignAux i).val.val :=
    (congrArg Fin.val hcol).symm
  have hcenter_eq :
      (o0 :: os)[(assignAux j).val.val]'((assignAux j).val.isLt) = optCenter := by
    simp only [optCenter, hval_eq]
  have hdi : M.d (pAt i) optCenter ≤ coveringRadius M o0 os (p0 :: ps) := by
    rw [← (assignAux i).property]
    exact distToSet_le_coveringRadius M o0 os (p0 :: ps) (pAt i) hpi_mem
  have hdj : M.d (pAt j) optCenter ≤ coveringRadius M o0 os (p0 :: ps) := by
    rw [← hcenter_eq, ← (assignAux j).property]
    exact distToSet_le_coveringRadius M o0 os (p0 :: ps) (pAt j) hpj_mem
  have hsep : coveringRadius M c0 cs (p0 :: ps) ≤ M.d (pAt i) (pAt j) :=
    hP_sep i.val j.val hpi_lt hpj_lt hij
  have htri : M.d (pAt i) (pAt j) ≤ M.d (pAt i) optCenter + M.d optCenter (pAt j) :=
    M.d_tri (pAt i) optCenter (pAt j)
  have hsym : M.d optCenter (pAt j) = M.d (pAt j) optCenter :=
    M.d_symm optCenter (pAt j)
  have hsum : M.d (pAt i) (pAt j) ≤
      coveringRadius M o0 os (p0 :: ps) + coveringRadius M o0 os (p0 :: ps) := by
    rw [hsym] at htri
    exact Nat.le_trans htri (Nat.add_le_add hdi hdj)
  have h2r : coveringRadius M o0 os (p0 :: ps) + coveringRadius M o0 os (p0 :: ps) =
      2 * coveringRadius M o0 os (p0 :: ps) := by
    rw [Nat.two_mul]
  rw [← h2r]
  exact Nat.le_trans hsep hsum

/-! ### Part 4: Deterministic Basin-Hit Guarantee (T1b) -/

/-- **Theorem T1b (Deterministic Basin-Hit Guarantee).**
    If the covering radius of center set `c0 :: cs` over candidate pool `pts` is at most
    the target basin radius `r0`, then for EVERY target solution `zStar ∈ pts`, there exists
    a selected center `c ∈ c0 :: cs` inside the `r0`-ball of `zStar` (`M.d c zStar ≤ r0`). -/
theorem deterministic_basin_hit {n : Nat} (M : FinMetricSpace n)
    (c0 : Fin n) (cs pts : List (Fin n)) (zStar : Fin n) (r0 : Nat)
    (hz : zStar ∈ pts)
    (hcov : coveringRadius M c0 cs pts ≤ r0) :
    ∃ c : Fin n, c ∈ c0 :: cs ∧ M.d c zStar ≤ r0 := by
  rcases distToSet_attained M c0 cs zStar with ⟨c, hmem, hdist⟩
  have hle : distToSet M c0 cs zStar ≤ coveringRadius M c0 cs pts :=
    distToSet_le_coveringRadius M c0 cs pts zStar hz
  refine ⟨c, hmem, ?_⟩
  rw [M.d_symm, ← hdist]
  exact Nat.le_trans hle hcov

/-- Corollary combining T1a + T1b: if there exists ANY `k`-center covering of radius `≤ r0 / 2`,
    then Gonzalez `k`-center packing deterministically hits `zStar` within `r0`. -/
theorem gonzalez_deterministic_basin_hit {n : Nat} (M : FinMetricSpace n)
    (p0 : Fin n) (ps : List (Fin n)) (c0 : Fin n) (hc0 : c0 ∈ p0 :: ps)
    (steps : Nat) (o0 : Fin n) (os : List (Fin n)) (hos : os.length = steps)
    (zStar : Fin n) (r0 : Nat)
    (hz : zStar ∈ p0 :: ps)
    (hopt : 2 * coveringRadius M o0 os (p0 :: ps) ≤ r0) :
    ∃ c : Fin n, c ∈ c0 :: gonzalezExtra M p0 ps c0 steps ∧ M.d c zStar ≤ r0 := by
  have h2 := gonzalez_two_approx M p0 ps c0 hc0 steps o0 os hos
  exact deterministic_basin_hit M c0 (gonzalezExtra M p0 ps c0 steps) (p0 :: ps) zStar r0 hz
    (Nat.le_trans h2 hopt)

/-! ### Part 5: Sharpness Witness (Factor 2 is Tight) -/

/-- 3-point line metric: `d(0,1)=1, d(1,2)=1, d(0,2)=2`. -/
def line3Dist (x y : Fin 3) : Nat :=
  match Nat.decLe x.val y.val with
  | isTrue _ => y.val - x.val
  | isFalse _ => x.val - y.val

def line3Metric : FinMetricSpace 3 where
  d := line3Dist
  d_self := by decide
  d_symm := by decide
  d_tri := by decide

/-- Sharpness witness: with `k = 1` (`steps = 0`) starting at endpoint `0`, Gonzalez has
    covering radius `2`, while optimal center `1` has covering radius `1`, achieving exact
    equality `coveringRadius = 2 * optRadius`. -/
theorem gonzalez_two_approx_sharp :
    let pts : List (Fin 3) := [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩]
    let c0 : Fin 3 := ⟨0, by decide⟩
    let o0 : Fin 3 := ⟨1, by decide⟩
    coveringRadius line3Metric c0 (gonzalezExtra line3Metric c0 [⟨1, by decide⟩, ⟨2, by decide⟩] c0 0) pts =
      2 * coveringRadius line3Metric o0 [] pts := by
  decide

/-! ### Axiom Audit -/
#print axioms fin_pigeonhole
#print axioms gonzalez_two_approx
#print axioms deterministic_basin_hit
#print axioms gonzalez_deterministic_basin_hit
#print axioms gonzalez_two_approx_sharp

end CoverTTC.MetricCovering
