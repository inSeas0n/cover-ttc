/-
  SphericalBlindSpot.lean — Pillar I (T4) of Cover-TTC
  Pure Init-only Lean 4.37.0 formalization (0 Mathlib, 0 sorryAx, 0 native_decide,
  0 grind, 0 Classical.choice; #print axioms ⊆ {propext, Quot.sound}).

  Proves:
  1. Exact Volume-Covering Lower Bound & Mandatory Uncovered Voronoi Hole (T4a):
     - Constructive discrete partition theorem: if N caps each have area ≤ sigmaNum
       and `N * sigmaNum < totalVol` (i.e. `N * sigma(rho) < 1`), then an explicit
       positive-measure uncovered Voronoi hole witness `ω ∈ Ω` MUST exist.
     - Abstract monotone-measure theorem: for any subadditive sphere measure `vol`,
       `N * sigmaNum < vol(univ)` implies `¬ (∀ x, ∃ i : Fin N, cap i x)`.
  2. Exact Integer Polar-Polytope Covering-Radius Bridge (T4b):
     - Pure-`Int` Cauchy-Schwarz inequality (`dotI u v ^ 2 ≤ normSqI u * normSqI v`).
     - Polar-polytope bridge matching `high-d-spherical-coverings`:
       for any facet `verts` with polar vector `p` (`⟨v, p⟩ = det > 0`, `‖p‖² * R2_den ≤ R2_num * det²`),
       vertex norm bound `‖v‖² ≤ U2`, and any positive-cone ray `x = ∑ λ_v v` (`‖x‖² > 0`),
       there exists `v* ∈ verts` satisfying
       `‖x‖² * ‖v*‖² * R2_den ≤ U2 * R2_num * ⟨x, v*⟩²`,
       i.e., `cos²(angle(x, v*)) ≥ 1 / (U2 * R_max²)`.
     - Concrete kernel-verified instantiation on `high-d-spherical-coverings`'s certified
       S^3 cross-polytope (`D=4, N=8`, `cov4_N8_cert.json`: `cos²(ρ) ≥ 1/4`, `ρ ≤ 60°`).
-/

namespace CoverTTC.SphericalBlindSpot

/-! ### Part 1: Exact Volume-Covering Lower Bound & Mandatory Voronoi Hole (T4a) -/

/-- Total measure of a finite measurable cell partition `Ω` with nonnegative cell weights `μ`. -/
def totalMeasure {α : Type} (μ : α → Nat) : List α → Nat
  | [] => 0
  | ω :: rest => μ ω + totalMeasure μ rest

/-- Measure of cells in `Ω` covered by indicator `cap : α → Bool`. -/
def capMeasure {α : Type} (μ : α → Nat) (cap : α → Bool) : List α → Nat
  | [] => 0
  | ω :: rest => (match cap ω with | true => μ ω | false => 0) + capMeasure μ cap rest

/-- Union indicator of a list of caps `caps`. -/
def unionCap {α : Type} : List (α → Bool) → α → Bool
  | [], _ => false
  | c :: cs, ω => c ω || unionCap cs ω

/-- Sum of individual cap measures across `caps`. -/
def sumCapMeasures {α : Type} (μ : α → Nat) (Ω : List α) : List (α → Bool) → Nat
  | [] => 0
  | c :: cs => capMeasure μ c Ω + sumCapMeasures μ Ω cs

theorem capMeasure_or_le {α : Type} (μ : α → Nat) (c1 c2 : α → Bool) (Ω : List α) :
    capMeasure μ (fun ω => c1 ω || c2 ω) Ω ≤ capMeasure μ c1 Ω + capMeasure μ c2 Ω := by
  induction Ω with
  | nil => exact Nat.le_refl 0
  | cons ω rest ih =>
    unfold capMeasure
    have hhead : (match (c1 ω || c2 ω) with | true => μ ω | false => 0) ≤
        (match c1 ω with | true => μ ω | false => 0) + (match c2 ω with | true => μ ω | false => 0) := by
      cases c1 ω <;> cases c2 ω
      · exact Nat.le_refl 0
      · dsimp only; rw [Nat.zero_add]; exact Nat.le_refl (μ ω)
      · dsimp only; rw [Nat.add_zero]; exact Nat.le_refl (μ ω)
      · dsimp only; exact Nat.le_add_right (μ ω) (μ ω)
    have hsum := Nat.add_le_add hhead ih
    have hreassoc : ((match c1 ω with | true => μ ω | false => 0) + (match c2 ω with | true => μ ω | false => 0)) +
        (capMeasure μ c1 rest + capMeasure μ c2 rest) =
        ((match c1 ω with | true => μ ω | false => 0) + capMeasure μ c1 rest) +
        ((match c2 ω with | true => μ ω | false => 0) + capMeasure μ c2 rest) := by
      simp only [Nat.add_assoc]
      rw [Nat.add_left_comm (match c2 ω with | true => μ ω | false => 0) (capMeasure μ c1 rest)]
    rw [← hreassoc]
    exact hsum

/-- Finite subadditivity: measure of union of caps is at most sum of individual cap measures. -/
theorem union_measure_le_sum {α : Type} (μ : α → Nat) (Ω : List α) (caps : List (α → Bool)) :
    capMeasure μ (unionCap caps) Ω ≤ sumCapMeasures μ Ω caps := by
  induction caps with
  | nil =>
    unfold sumCapMeasures
    have hzero : ∀ L : List α, capMeasure μ (unionCap []) L = 0 := by
      intro L
      induction L with
      | nil => rfl
      | cons _ tl iht =>
        unfold capMeasure unionCap
        rw [Nat.zero_add]
        exact iht
    rw [hzero Ω]
    exact Nat.le_refl 0
  | cons c cs ih =>
    unfold sumCapMeasures
    have h1 : capMeasure μ (fun ω => c ω || unionCap cs ω) Ω ≤
        capMeasure μ c Ω + capMeasure μ (unionCap cs) Ω :=
      capMeasure_or_le μ c (unionCap cs) Ω
    exact Nat.le_trans h1 (Nat.add_le_add_left ih _)

theorem sumCapMeasures_le_mul {α : Type} (μ : α → Nat) (Ω : List α)
    (caps : List (α → Bool)) (sigmaNum : Nat)
    (hcap : ∀ c : α → Bool, c ∈ caps → capMeasure μ c Ω ≤ sigmaNum) :
    sumCapMeasures μ Ω caps ≤ caps.length * sigmaNum := by
  induction caps with
  | nil =>
    unfold sumCapMeasures
    simp only [List.length_nil, Nat.zero_mul]
    exact Nat.le_refl 0
  | cons c cs ih =>
    unfold sumCapMeasures
    have hc := hcap c (List.Mem.head _)
    have hcs := ih (fun c' hc' => hcap c' (List.Mem.tail _ hc'))
    have hlen : (c :: cs).length * sigmaNum = sigmaNum + cs.length * sigmaNum := by
      rw [List.length_cons, Nat.add_mul, Nat.one_mul, Nat.add_comm]
    rw [hlen]
    exact Nat.add_le_add hc hcs

theorem capMeasure_eq_total_of_covered {α : Type} (μ : α → Nat) (ind : α → Bool)
    (Ω : List α) (hcov : ∀ ω : α, ω ∈ Ω → ind ω = true) :
    capMeasure μ ind Ω = totalMeasure μ Ω := by
  induction Ω with
  | nil => rfl
  | cons ω rest ih =>
    unfold capMeasure totalMeasure
    have hw := hcov ω (List.Mem.head _)
    rw [hw]
    exact congrArg (μ ω + ·) (ih (fun x hx => hcov x (List.Mem.tail _ hx)))

/-- **Theorem T4a-1 (Necessary Volume-Covering Lower Bound: `N * σ(ρ) ≥ 1`).**
    If `caps` (`N = caps.length`) covers every cell of `Ω`, and each cap has measure `≤ sigmaNum`,
    then `totalMeasure μ Ω ≤ caps.length * sigmaNum`. -/
theorem covering_volume_lower_bound {α : Type} (μ : α → Nat) (Ω : List α)
    (caps : List (α → Bool)) (sigmaNum : Nat)
    (hcap : ∀ c : α → Bool, c ∈ caps → capMeasure μ c Ω ≤ sigmaNum)
    (hcov : ∀ ω : α, ω ∈ Ω → unionCap caps ω = true) :
    totalMeasure μ Ω ≤ caps.length * sigmaNum := by
  rw [← capMeasure_eq_total_of_covered μ (unionCap caps) Ω hcov]
  exact Nat.le_trans (union_measure_le_sum μ Ω caps) (sumCapMeasures_le_mul μ Ω caps sigmaNum hcap)

/-- Helper: if `capMeasure μ ind Ω < totalMeasure μ Ω`, constructively produce a witness cell
    `ω ∈ Ω` with `0 < μ ω` and `ind ω = false`. -/
theorem exists_uncovered_of_measure_lt {α : Type} (μ : α → Nat) (ind : α → Bool) (Ω : List α)
    (hlt : capMeasure μ ind Ω < totalMeasure μ Ω) :
    ∃ ω : α, ω ∈ Ω ∧ 0 < μ ω ∧ ind ω = false := by
  induction Ω with
  | nil =>
    unfold capMeasure totalMeasure at hlt
    exact False.elim (Nat.lt_irrefl 0 hlt)
  | cons ω rest ih =>
    unfold capMeasure totalMeasure at hlt
    cases hind : ind ω with
    | false =>
      rw [hind] at hlt
      dsimp only at hlt
      rw [Nat.zero_add] at hlt
      cases Nat.decLt 0 (μ ω) with
      | isTrue hpos =>
        exact ⟨ω, List.Mem.head _, hpos, hind⟩
      | isFalse hzero =>
        have hμ0 : μ ω = 0 := Nat.eq_zero_of_le_zero (Nat.le_of_not_lt hzero)
        rw [hμ0, Nat.zero_add] at hlt
        rcases ih hlt with ⟨w, hw, hpos, hf⟩
        exact ⟨w, List.Mem.tail _ hw, hpos, hf⟩
    | true =>
      rw [hind] at hlt
      dsimp only at hlt
      have hrest : capMeasure μ ind rest < totalMeasure μ rest := Nat.lt_of_add_lt_add_left hlt
      rcases ih hrest with ⟨w, hw, hpos, hf⟩
      exact ⟨w, List.Mem.tail _ hw, hpos, hf⟩

/-- **Theorem T4a-2 (Mandatory Uncovered Voronoi Hole when `N * σ(ρ) < 1`).**
    If `N * sigmaNum < totalMeasure μ Ω` and every cap has area `≤ sigmaNum`, then
    constructively there exists an explicit positive-measure uncovered Voronoi hole `ω ∈ Ω`
    missed by EVERY center cap in `caps`. -/
theorem exists_uncovered_voronoi_hole {α : Type} (μ : α → Nat) (Ω : List α)
    (caps : List (α → Bool)) (sigmaNum : Nat)
    (hcap : ∀ c : α → Bool, c ∈ caps → capMeasure μ c Ω ≤ sigmaNum)
    (hunder : caps.length * sigmaNum < totalMeasure μ Ω) :
    ∃ ω : α, ω ∈ Ω ∧ 0 < μ ω ∧ unionCap caps ω = false := by
  have hle : capMeasure μ (unionCap caps) Ω ≤ caps.length * sigmaNum :=
    Nat.le_trans (union_measure_le_sum μ Ω caps) (sumCapMeasures_le_mul μ Ω caps sigmaNum hcap)
  exact exists_uncovered_of_measure_lt μ (unionCap caps) Ω (Nat.lt_of_le_of_lt hle hunder)

/-- Abstract subadditive sphere measure (continuous / uncountable domain `X`). -/
structure AbstractSphereMeasure (X : Type) where
  vol : (X → Prop) → Nat
  totalVol : Nat
  vol_univ : vol (fun _ => True) = totalVol
  vol_empty : vol (fun _ => False) = 0
  vol_mono : ∀ (A B : X → Prop), (∀ x, A x → B x) → vol A ≤ vol B
  vol_union_le : ∀ (A B : X → Prop), vol (fun x => A x ∨ B x) ≤ vol A + vol B

theorem abstract_union_le {X : Type} (S : AbstractSphereMeasure X) :
    ∀ (N : Nat) (cap : Fin N → X → Prop) (sigmaNum : Nat),
      (∀ i : Fin N, S.vol (cap i) ≤ sigmaNum) →
      S.vol (fun x => ∃ i : Fin N, cap i x) ≤ N * sigmaNum
  | 0, cap, sigmaNum, _ => by
    have h0 : S.vol (fun x => ∃ i : Fin 0, cap i x) ≤ 0 := by
      have h1 := S.vol_mono (fun x => ∃ i : Fin 0, cap i x) (fun _ => False)
        (fun _ ⟨i, _⟩ => Fin.elim0 i)
      rw [S.vol_empty] at h1
      exact h1
    rw [Nat.zero_mul]
    exact h0
  | N + 1, cap, sigmaNum, hcap => by
    let capInit : Fin N → X → Prop := fun i x => cap ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ x
    let last : Fin (N + 1) := ⟨N, Nat.lt_succ_self N⟩
    have hmono : S.vol (fun x => ∃ i : Fin (N + 1), cap i x) ≤
        S.vol (fun x => cap last x ∨ ∃ i : Fin N, capInit i x) := by
      apply S.vol_mono
      intro x ⟨i, hi⟩
      cases Nat.decEq i.val N with
      | isTrue heq =>
        have hlast : i = last := Fin.ext heq
        exact Or.inl (hlast ▸ hi)
      | isFalse hne =>
        have hlt : i.val < N := Nat.lt_of_le_of_ne (Nat.le_of_lt_succ i.isLt) hne
        exact Or.inr ⟨⟨i.val, hlt⟩, hi⟩
    have hunion := S.vol_union_le (cap last) (fun x => ∃ i : Fin N, capInit i x)
    have hih := abstract_union_le S N capInit sigmaNum
      (fun i => hcap ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
    have hlast_le := hcap last
    have hcomb : S.vol (cap last) + S.vol (fun x => ∃ i : Fin N, capInit i x) ≤
        (N + 1) * sigmaNum := by
      rw [Nat.add_mul, Nat.one_mul, Nat.add_comm (N * sigmaNum) sigmaNum]
      exact Nat.add_le_add hlast_le hih
    exact Nat.le_trans hmono (Nat.le_trans hunion hcomb)

/-- **Theorem T4a-3 (Continuous Abstract Volume-Covering Obstruction).**
    For ANY abstract subadditive sphere measure `S`, if `N * sigmaNum < S.totalVol` and each cap
    has measure `≤ sigmaNum`, then the `N` caps CANNOT cover `X` (a Voronoi hole MUST exist). -/
theorem abstract_voronoi_hole_obstruction {X : Type} (S : AbstractSphereMeasure X)
    (N : Nat) (cap : Fin N → X → Prop) (sigmaNum : Nat)
    (hcap : ∀ i : Fin N, S.vol (cap i) ≤ sigmaNum)
    (hunder : N * sigmaNum < S.totalVol) :
    ¬ (∀ x : X, ∃ i : Fin N, cap i x) := by
  intro hcov
  have h1 : S.totalVol ≤ S.vol (fun x => ∃ i : Fin N, cap i x) := by
    rw [← S.vol_univ]
    exact S.vol_mono (fun _ => True) (fun x => ∃ i : Fin N, cap i x) (fun x _ => hcov x)
  have h2 := abstract_union_le S N cap sigmaNum hcap
  exact Nat.not_lt_of_ge (Nat.le_trans h1 h2) hunder

/-! ### Part 2: Exact Integer Cauchy-Schwarz & Polar-Polytope Bridge (T4b) -/

/-- Exact integer inner product on `List Int`. -/
def dotI : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: us, b :: vs => a * b + dotI us vs

/-- Exact integer squared Euclidean norm `‖u‖² = ⟨u, u⟩`. -/
def normSqI (u : List Int) : Int := dotI u u

theorem sq_nonneg_int (z : Int) : 0 ≤ z * z := by
  cases z with
  | ofNat m => exact Int.natCast_nonneg (m * m)
  | negSucc m =>
    have : Int.negSucc m * Int.negSucc m = Int.ofNat ((m + 1) * (m + 1)) := rfl
    rw [this]
    exact Int.natCast_nonneg _

theorem two_mul_le_sq_add_sq (x y : Int) : 2 * (x * y) ≤ x * x + y * y := by
  have h := sq_nonneg_int (x - y)
  have hexp : (x - y) * (x - y) = (x * x + y * y) - 2 * (x * y) := by
    have h1 : (x - y) * (x - y) = x * x - x * y - (y * x - y * y) := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    have h2 : y * x = x * y := Int.mul_comm y x
    rw [h1, h2]
    calc x * x - x * y - (x * y - y * y)
        = x * x - x * y + (y * y - x * y) := by
            rw [Int.sub_eq_add_neg, Int.neg_sub]
      _ = x * x + y * y - (x * y + x * y) := by
            rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.neg_add]
            simp only [Int.add_assoc]
            rw [Int.add_left_comm (-(x * y)) (y * y) (-(x * y))]
      _ = (x * x + y * y) - 2 * (x * y) := by
            have h2xy : 2 * (x * y) = x * y + x * y := by
              rw [Int.two_mul]
            rw [h2xy]
  rw [hexp] at h
  exact Int.le_of_sub_nonneg h

theorem dotI_comm : ∀ (u v : List Int), dotI u v = dotI v u
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | a :: us, b :: vs => by
    unfold dotI
    rw [Int.mul_comm a b, dotI_comm us vs]

theorem normSqI_nonneg : ∀ (u : List Int), 0 ≤ normSqI u
  | [] => Int.le_refl 0
  | a :: us => by
    show 0 ≤ a * a + normSqI us
    exact Int.add_nonneg (sq_nonneg_int a) (normSqI_nonneg us)

/-- Cross-term AM-GM helper for Cauchy-Schwarz:
    `2 * a * b * dotI us vs ≤ a * a * normSqI vs + b * b * normSqI us`. -/
theorem cross_sq_bound (a b : Int) : ∀ (us vs : List Int), us.length = vs.length →
    2 * (a * b * dotI us vs) ≤ a * a * normSqI vs + b * b * normSqI us
  | [], [], _ => by
    show 2 * (a * b * 0) ≤ a * a * 0 + b * b * 0
    rw [Int.mul_zero, Int.mul_zero, Int.mul_zero, Int.mul_zero, Int.add_zero]
    exact Int.le_refl 0
  | _ :: _, [], h => by cases h
  | [], _ :: _, h => by cases h
  | x :: us, y :: vs, hlen => by
    have htl : us.length = vs.length := Nat.succ.inj hlen
    have ih := cross_sq_bound a b us vs htl
    have hterm := two_mul_le_sq_add_sq (a * y) (b * x)
    have hhead_L : (a * y) * (b * x) = a * b * (x * y) := by
      calc (a * y) * (b * x)
          = a * (y * (b * x)) := Int.mul_assoc a y (b * x)
        _ = a * (b * (x * y)) := by rw [Int.mul_left_comm y b x, Int.mul_comm y x]
        _ = a * b * (x * y) := (Int.mul_assoc a b (x * y)).symm
    have hhead_R1 : (a * y) * (a * y) = a * a * (y * y) := by
      calc (a * y) * (a * y)
          = a * (y * (a * y)) := Int.mul_assoc _ _ _
        _ = a * (a * (y * y)) := by rw [Int.mul_left_comm y a y]
        _ = a * a * (y * y) := (Int.mul_assoc _ _ _).symm
    have hhead_R2 : (b * x) * (b * x) = b * b * (x * x) := by
      calc (b * x) * (b * x)
          = b * (x * (b * x)) := Int.mul_assoc _ _ _
        _ = b * (b * (x * x)) := by rw [Int.mul_left_comm x b x]
        _ = b * b * (x * x) := (Int.mul_assoc _ _ _).symm
    rw [hhead_L, hhead_R1, hhead_R2] at hterm
    show 2 * (a * b * (x * y + dotI us vs)) ≤
      a * a * (y * y + normSqI vs) + b * b * (x * x + normSqI us)
    rw [Int.mul_add (a * b), Int.mul_add 2, Int.mul_add (a * a), Int.mul_add (b * b)]
    have hsum := Int.add_le_add hterm ih
    have hR : (a * a * (y * y) + b * b * (x * x)) + (a * a * normSqI vs + b * b * normSqI us) =
        (a * a * (y * y) + a * a * normSqI vs) + (b * b * (x * x) + b * b * normSqI us) := by
      simp only [Int.add_assoc]
      rw [Int.add_left_comm (b * b * (x * x)) (a * a * normSqI vs)]
    rw [← hR]
    exact hsum

/-- **Exact Integer Cauchy-Schwarz Inequality**:
    For any `u v : List Int` with `u.length = v.length`, `⟨u, v⟩² ≤ ‖u‖² * ‖v‖²`. -/
theorem cauchy_schwarz_int : ∀ (u v : List Int), u.length = v.length →
    dotI u v * dotI u v ≤ normSqI u * normSqI v
  | [], [], _ => Int.le_refl 0
  | _ :: _, [], h => by cases h
  | [], _ :: _, h => by cases h
  | a :: us, b :: vs, hlen => by
    have htl : us.length = vs.length := Nat.succ.inj hlen
    have ih := cauchy_schwarz_int us vs htl
    have hcross := cross_sq_bound a b us vs htl
    show (a * b + dotI us vs) * (a * b + dotI us vs) ≤
      (a * a + normSqI us) * (b * b + normSqI vs)
    have hL : (a * b + dotI us vs) * (a * b + dotI us vs) =
        (a * a) * (b * b) + 2 * (a * b * dotI us vs) + dotI us vs * dotI us vs := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      have hab : (a * b) * (a * b) = (a * a) * (b * b) := by
        calc (a * b) * (a * b) = a * (b * (a * b)) := Int.mul_assoc _ _ _
          _ = a * (a * (b * b)) := by rw [Int.mul_left_comm b a b]
          _ = (a * a) * (b * b) := (Int.mul_assoc _ _ _).symm
      have hmid : dotI us vs * (a * b) = a * b * dotI us vs := Int.mul_comm _ _
      rw [hab, hmid, Int.two_mul]
      simp only [Int.add_assoc]
    have hR : (a * a + normSqI us) * (b * b + normSqI vs) =
        (a * a) * (b * b) + (a * a * normSqI vs + b * b * normSqI us) + normSqI us * normSqI vs := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      have hcomm : normSqI us * (b * b) = b * b * normSqI us := Int.mul_comm _ _
      rw [hcomm]
      simp only [Int.add_assoc]
    rw [hL, hR]
    exact Int.add_le_add (Int.add_le_add_left hcross _) ih

/-- Vector operations for exact integer cone combinations `∑ λ_i v_i`. -/
def zeroVec : Nat → List Int
  | 0 => []
  | D + 1 => 0 :: zeroVec D

def addVec : List Int → List Int → List Int
  | [], v => v
  | u, [] => u
  | a :: us, b :: vs => (a + b) :: addVec us vs

def scaleVec (c : Int) : List Int → List Int
  | [] => []
  | a :: us => (c * a) :: scaleVec c us

def linComb (D : Nat) : List Int → List (List Int) → List Int
  | [], _ => zeroVec D
  | _, [] => zeroVec D
  | l :: ls, v :: vs => addVec (scaleVec l v) (linComb D ls vs)

def sumInt : List Int → Int
  | [] => 0
  | l :: ls => l + sumInt ls

theorem zeroVec_length (D : Nat) : (zeroVec D).length = D := by
  induction D with
  | zero => rfl
  | succ D ih => exact congrArg Nat.succ ih

theorem scaleVec_length (c : Int) (v : List Int) : (scaleVec c v).length = v.length := by
  induction v with
  | nil => rfl
  | cons _ tl ih => exact congrArg Nat.succ ih

theorem addVec_length : ∀ (u v : List Int), u.length = v.length → (addVec u v).length = u.length
  | [], [], _ => rfl
  | _ :: _, [], h => by cases h
  | [], _ :: _, h => by cases h
  | _ :: us, _ :: vs, h => congrArg Nat.succ (addVec_length us vs (Nat.succ.inj h))

theorem dotI_zeroVec : ∀ (D : Nat) (p : List Int), dotI (zeroVec D) p = 0
  | 0, _ => rfl
  | D + 1, [] => rfl
  | D + 1, b :: ps => by
    show 0 * b + dotI (zeroVec D) ps = 0
    rw [Int.zero_mul, Int.zero_add]
    exact dotI_zeroVec D ps

theorem dotI_scaleVec (c : Int) : ∀ (v p : List Int), dotI (scaleVec c v) p = c * dotI v p
  | [], _ => by unfold scaleVec dotI; rw [Int.mul_zero]
  | _ :: _, [] => by unfold scaleVec dotI; rw [Int.mul_zero]
  | a :: vs, b :: ps => by
    show (c * a) * b + dotI (scaleVec c vs) ps = c * (a * b + dotI vs ps)
    rw [dotI_scaleVec c vs ps, Int.mul_add, Int.mul_assoc]

theorem dotI_addVec : ∀ (u v p : List Int), u.length = v.length →
    dotI (addVec u v) p = dotI u p + dotI v p
  | [], [], _, _ => rfl
  | _ :: _, [], _, h => False.elim (Nat.noConfusion h)
  | [], _ :: _, _, h => False.elim (Nat.noConfusion h)
  | _ :: _, _ :: _, [], _ => rfl
  | a :: us, b :: vs, c :: ps, h => by
    show (a + b) * c + dotI (addVec us vs) ps = (a * c + dotI us ps) + (b * c + dotI vs ps)
    rw [dotI_addVec us vs ps (Nat.succ.inj h), Int.add_mul]
    simp only [Int.add_assoc]
    rw [Int.add_left_comm (b * c) (dotI us ps)]

theorem linComb_length (D : Nat) : ∀ (ls : List Int) (vs : List (List Int)),
    (∀ v : List Int, v ∈ vs → v.length = D) →
    (linComb D ls vs).length = D
  | [], _, _ => zeroVec_length D
  | _ :: _, [], _ => zeroVec_length D
  | l :: ls, v :: vs, hlen => by
    unfold linComb
    have hv : v.length = D := hlen v (List.Mem.head _)
    have hrest : (linComb D ls vs).length = D :=
      linComb_length D ls vs (fun w hw => hlen w (List.Mem.tail _ hw))
    have hsc : (scaleVec l v).length = D := by rw [scaleVec_length, hv]
    have hadd := addVec_length (scaleVec l v) (linComb D ls vs) (by rw [hsc, hrest])
    rw [hadd, hsc]

/-- Linearity of `dotI` on cone combinations: if `⟨v, p⟩ = det` for every `v ∈ vs`,
    then `⟨linComb D ls vs, p⟩ = sumInt ls * det` (when `ls.length = vs.length`). -/
theorem dotI_linComb_const (D : Nat) (p : List Int) (det : Int) :
    ∀ (ls : List Int) (vs : List (List Int)),
      ls.length = vs.length →
      (∀ v : List Int, v ∈ vs → v.length = D) →
      (∀ v : List Int, v ∈ vs → dotI v p = det) →
      dotI (linComb D ls vs) p = sumInt ls * det
  | [], [], _, _, _ => by
    unfold linComb sumInt
    rw [dotI_zeroVec, Int.zero_mul]
  | _ :: _, [], h, _, _ => by cases h
  | [], _ :: _, h, _, _ => by cases h
  | l :: ls, v :: vs, hlen, hdim, hdot => by
    unfold linComb sumInt
    have hv_dim : v.length = D := hdim v (List.Mem.head _)
    have hrest_dim : (linComb D ls vs).length = D :=
      linComb_length D ls vs (fun w hw => hdim w (List.Mem.tail _ hw))
    have hsc_dim : (scaleVec l v).length = (linComb D ls vs).length := by
      rw [scaleVec_length, hv_dim, hrest_dim]
    rw [dotI_addVec _ _ p hsc_dim, dotI_scaleVec, hdot v (List.Mem.head _)]
    rw [dotI_linComb_const D p det ls vs (Nat.succ.inj hlen)
      (fun w hw => hdim w (List.Mem.tail _ hw))
      (fun w hw => hdot w (List.Mem.tail _ hw))]
    rw [Int.add_mul]

/-- Upper bound for `⟨linComb D ls vs, x⟩` when all cone weights `l ≥ 0` and every `⟨v, x⟩ ≤ M`. -/
theorem dotI_linComb_le_max (D : Nat) (x : List Int) (M : Int) :
    ∀ (ls : List Int) (vs : List (List Int)),
      ls.length = vs.length →
      (∀ v : List Int, v ∈ vs → v.length = D) →
      (∀ l : Int, l ∈ ls → 0 ≤ l) →
      (∀ v : List Int, v ∈ vs → dotI x v ≤ M) →
      dotI (linComb D ls vs) x ≤ sumInt ls * M
  | [], [], _, _, _, _ => by
    unfold linComb sumInt
    rw [dotI_zeroVec, Int.zero_mul]
    exact Int.le_refl 0
  | _ :: _, [], h, _, _, _ => by cases h
  | [], _ :: _, h, _, _, _ => by cases h
  | l :: ls, v :: vs, hlen, hdim, hnonneg, hle => by
    unfold linComb sumInt
    have hv_dim : v.length = D := hdim v (List.Mem.head _)
    have hrest_dim : (linComb D ls vs).length = D :=
      linComb_length D ls vs (fun w hw => hdim w (List.Mem.tail _ hw))
    have hsc_dim : (scaleVec l v).length = (linComb D ls vs).length := by
      rw [scaleVec_length, hv_dim, hrest_dim]
    rw [dotI_addVec _ _ x hsc_dim, dotI_scaleVec, dotI_comm v x]
    have hl : 0 ≤ l := hnonneg l (List.Mem.head _)
    have hvx : dotI x v ≤ M := hle v (List.Mem.head _)
    have hterm : l * dotI x v ≤ l * M := Int.mul_le_mul_of_nonneg_left hvx hl
    have hrec := dotI_linComb_le_max D x M ls vs (Nat.succ.inj hlen)
      (fun w hw => hdim w (List.Mem.tail _ hw))
      (fun l' hl' => hnonneg l' (List.Mem.tail _ hl'))
      (fun w hw => hle w (List.Mem.tail _ hw))
    rw [Int.add_mul]
    exact Int.add_le_add hterm hrec

theorem sumInt_nonneg : ∀ (ls : List Int), (∀ l : Int, l ∈ ls → 0 ≤ l) → 0 ≤ sumInt ls
  | [], _ => Int.le_refl 0
  | l :: ls, h => by
    unfold sumInt
    exact Int.add_nonneg (h l (List.Mem.head _))
      (sumInt_nonneg ls (fun l' hl' => h l' (List.Mem.tail _ hl')))

/-- Constructive argmax vertex maximizing `dotI x v` over a nonempty facet `v0 :: vs`. -/
def argmaxDotAux (x : List Int) (best : List Int) : List (List Int) → List Int
  | [] => best
  | v :: vs =>
    match Int.decLt (dotI x best) (dotI x v) with
    | isTrue _ => argmaxDotAux x v vs
    | isFalse _ => argmaxDotAux x best vs

theorem argmaxDotAux_mem (x best : List Int) (vs : List (List Int)) :
    argmaxDotAux x best vs ∈ best :: vs := by
  induction vs generalizing best with
  | nil => exact List.Mem.head _
  | cons v vs ih =>
    unfold argmaxDotAux
    cases Int.decLt (dotI x best) (dotI x v) with
    | isTrue _ => exact List.Mem.tail _ (ih v)
    | isFalse _ =>
      rcases List.mem_cons.mp (ih best) with hhead | hr
      · rw [hhead]; exact List.Mem.head _
      · exact List.Mem.tail _ (List.Mem.tail _ hr)

theorem argmaxDotAux_ge (x best : List Int) (vs : List (List Int)) :
    dotI x best ≤ dotI x (argmaxDotAux x best vs) ∧
    ∀ v : List Int, v ∈ vs → dotI x v ≤ dotI x (argmaxDotAux x best vs) := by
  induction vs generalizing best with
  | nil => exact ⟨Int.le_refl _, fun _ hv => by cases hv⟩
  | cons v vs ih =>
    unfold argmaxDotAux
    cases Int.decLt (dotI x best) (dotI x v) with
    | isTrue hlt =>
      rcases ih v with ⟨hv, hvs⟩
      refine ⟨Int.le_trans (Int.le_of_lt hlt) hv, ?_⟩
      intro w hw
      rcases List.mem_cons.mp hw with rfl | hw'
      · exact hv
      · exact hvs w hw'
    | isFalse hge =>
      rcases ih best with ⟨hb, hvs⟩
      refine ⟨hb, ?_⟩
      intro w hw
      rcases List.mem_cons.mp hw with rfl | hw'
      · exact Int.le_trans (Int.not_lt.mp hge) hb
      · exact hvs w hw'

/-- Positive cancellation for `Int` multiplication: if `0 < c` and `a * c ≤ b * c`, then `a ≤ b`. -/
theorem int_le_of_mul_le_mul_right {a b c : Int} (hc : 0 < c) (h : a * c ≤ b * c) : a ≤ b := by
  cases Int.decLe a b with
  | isTrue hle => exact hle
  | isFalse hgt =>
    have hlt : b < a := Int.not_le.mp hgt
    have hdiff_pos : 0 < a - b := Int.sub_pos.mpr hlt
    have hprod_pos : 0 < (a - b) * c := Int.mul_pos hdiff_pos hc
    rw [Int.sub_mul] at hprod_pos
    have hlt_mul : b * c < a * c := Int.sub_pos.mp hprod_pos
    exact False.elim (Int.not_le.mpr hlt_mul h)

/-- **Theorem T4b (Exact Integer Polar-Polytope Covering-Radius Bridge).**
    Directly bridges `high-d-spherical-coverings` exact integer polar certificates to spherical
    covering guarantees:
    Given a facet `v0 :: vs` of integer vertices in `ℤ^D` with `‖v‖² ≤ U2`, exact polar vector `p`
    satisfying `⟨v, p⟩ = det > 0` for every `v ∈ v0 :: vs` and `‖p‖² * R2_den ≤ R2_num * det²`,
    for ANY nonzero ray `x = ∑ λ_i v_i` in the positive cone of the facet (`λ_i ≥ 0`, `‖x‖² > 0`),
    there exists a facet vertex `vStar ∈ v0 :: vs` with `0 ≤ ⟨x, vStar⟩` and
    `‖x‖² * ‖vStar‖² * R2_den ≤ U2 * R2_num * ⟨x, vStar⟩²`,
    i.e., `cos²(angle(x, vStar)) ≥ R2_den / (U2 * R2_num) = 1 / (U2 * R_max²)`. -/
theorem polar_polytope_covering_bound
    (D : Nat) (U2 R2_num R2_den det : Int)
    (_hU2 : 0 < U2) (hR2_num : 0 < R2_num) (hR2_den : 0 < R2_den) (hdet : 0 < det)
    (v0 : List Int) (vs : List (List Int)) (p : List Int)
    (hp_dim : p.length = D)
    (hv_dim : ∀ v : List Int, v ∈ v0 :: vs → v.length = D)
    (hv_norm : ∀ v : List Int, v ∈ v0 :: vs → normSqI v ≤ U2)
    (hpolar_eq : ∀ v : List Int, v ∈ v0 :: vs → dotI v p = det)
    (hpolar_rad : normSqI p * R2_den ≤ R2_num * (det * det))
    (ls : List Int) (hlen : ls.length = (v0 :: vs).length)
    (hlam_nonneg : ∀ l : Int, l ∈ ls → 0 ≤ l)
    (hx_pos : 0 < normSqI (linComb D ls (v0 :: vs))) :
    ∃ vStar : List Int, vStar ∈ v0 :: vs ∧
      0 ≤ dotI (linComb D ls (v0 :: vs)) vStar ∧
      normSqI (linComb D ls (v0 :: vs)) * normSqI vStar * R2_den ≤
        U2 * R2_num * (dotI (linComb D ls (v0 :: vs)) vStar * dotI (linComb D ls (v0 :: vs)) vStar) := by
  let x := linComb D ls (v0 :: vs)
  let vStar := argmaxDotAux x v0 vs
  let Mdot := dotI x vStar
  let S := sumInt ls
  have hvStar_mem : vStar ∈ v0 :: vs := argmaxDotAux_mem x v0 vs
  have hx_dim : x.length = D := linComb_length D ls (v0 :: vs) hv_dim
  have hS_nonneg : 0 ≤ S := sumInt_nonneg ls hlam_nonneg
  -- Step 1: `⟨x, p⟩ = S * det`
  have hxp : dotI x p = S * det := dotI_linComb_const D p det ls (v0 :: vs) hlen hv_dim hpolar_eq
  -- Step 2: `‖x‖² = ⟨x, x⟩ ≤ S * Mdot`
  have hmax_all : ∀ v : List Int, v ∈ v0 :: vs → dotI x v ≤ Mdot := by
    intro v hv
    rcases argmaxDotAux_ge x v0 vs with ⟨hv0, hvs⟩
    rcases List.mem_cons.mp hv with rfl | hv'
    · exact hv0
    · exact hvs v hv'
  have hnx_le : normSqI x ≤ S * Mdot :=
    dotI_linComb_le_max D x Mdot ls (v0 :: vs) hlen hv_dim hlam_nonneg hmax_all
  -- Hence `Mdot ≥ 0` (if `Mdot < 0`, `S * Mdot ≤ 0 < normSqI x`, contradiction!)
  have hMdot_nonneg : 0 ≤ Mdot := by
    cases Int.decLe 0 Mdot with
    | isTrue hge => exact hge
    | isFalse hlt =>
      have hneg : Mdot ≤ 0 := Int.le_of_lt (Int.not_le.mp hlt)
      have hprod_le : S * Mdot ≤ 0 := by
        have h0 := Int.mul_le_mul_of_nonneg_left hneg hS_nonneg
        rw [Int.mul_zero] at h0
        exact h0
      have hbad : normSqI x ≤ 0 := Int.le_trans hnx_le hprod_le
      exact False.elim (Int.not_lt.mpr hbad hx_pos)
  -- Step 3: Square `0 < ‖x‖² ≤ S * Mdot`: `‖x‖⁴ ≤ S² * Mdot²`
  have hnx_nonneg : 0 ≤ normSqI x := Int.le_of_lt hx_pos
  have hSM_nonneg : 0 ≤ S * Mdot := Int.mul_nonneg hS_nonneg hMdot_nonneg
  have hsq_nx : normSqI x * normSqI x ≤ (S * Mdot) * (S * Mdot) :=
    Int.le_trans (Int.mul_le_mul_of_nonneg_left hnx_le hnx_nonneg)
      (Int.mul_le_mul_of_nonneg_right hnx_le hSM_nonneg)
  -- Step 4: By Cauchy-Schwarz, `(S * det)² = ⟨x, p⟩² ≤ ‖x‖² * ‖p‖²`
  have hcs : (S * det) * (S * det) ≤ normSqI x * normSqI p := by
    rw [← hxp]
    exact cauchy_schwarz_int x p (by rw [hx_dim, hp_dim])
  -- Step 5: Combine `hsq_nx` (times `det²`) with `hcs` (times `Mdot²`):
  -- `‖x‖⁴ * det² ≤ (S * Mdot)² * det² = (S * det)² * Mdot² ≤ ‖x‖² * ‖p‖² * Mdot²`
  have hdet2_pos : 0 < det * det := Int.mul_pos hdet hdet
  have hMdot2_nonneg : 0 ≤ Mdot * Mdot := sq_nonneg_int Mdot
  have h1 : normSqI x * normSqI x * (det * det) ≤ (S * Mdot) * (S * Mdot) * (det * det) :=
    Int.mul_le_mul_of_nonneg_right hsq_nx (Int.le_of_lt hdet2_pos)
  have hrearr : (S * Mdot) * (S * Mdot) * (det * det) =
      ((S * det) * (S * det)) * (Mdot * Mdot) := by
    calc (S * Mdot) * (S * Mdot) * (det * det)
        = (S * S) * (Mdot * Mdot) * (det * det) := by
            have hSM : (S * Mdot) * (S * Mdot) = (S * S) * (Mdot * Mdot) := by
              calc (S * Mdot) * (S * Mdot) = S * (Mdot * (S * Mdot)) := Int.mul_assoc _ _ _
                _ = S * (S * (Mdot * Mdot)) := by rw [Int.mul_left_comm Mdot S Mdot]
                _ = (S * S) * (Mdot * Mdot) := (Int.mul_assoc _ _ _).symm
            rw [hSM]
      _ = (S * S) * (det * det) * (Mdot * Mdot) := by
            rw [Int.mul_assoc (S * S), Int.mul_comm (Mdot * Mdot) (det * det), ← Int.mul_assoc]
      _ = ((S * det) * (S * det)) * (Mdot * Mdot) := by
            have hSD : (S * det) * (S * det) = (S * S) * (det * det) := by
              calc (S * det) * (S * det) = S * (det * (S * det)) := Int.mul_assoc _ _ _
                _ = S * (S * (det * det)) := by rw [Int.mul_left_comm det S det]
                _ = (S * S) * (det * det) := (Int.mul_assoc _ _ _).symm
            rw [hSD]
  have h2 : ((S * det) * (S * det)) * (Mdot * Mdot) ≤ (normSqI x * normSqI p) * (Mdot * Mdot) :=
    Int.mul_le_mul_of_nonneg_right hcs hMdot2_nonneg
  have h3 : normSqI x * (det * det) * normSqI x ≤ normSqI p * (Mdot * Mdot) * normSqI x := by
    have hL : normSqI x * (det * det) * normSqI x = normSqI x * normSqI x * (det * det) := by
      rw [Int.mul_assoc, Int.mul_comm (det * det) (normSqI x), ← Int.mul_assoc]
    have hR : normSqI p * (Mdot * Mdot) * normSqI x = (normSqI x * normSqI p) * (Mdot * Mdot) := by
      rw [Int.mul_comm (normSqI p * (Mdot * Mdot)) (normSqI x), ← Int.mul_assoc]
    rw [hL, hR]
    exact Int.le_trans h1 (hrearr ▸ h2)
  -- Cancel `normSqI x > 0`!
  have h4 : normSqI x * (det * det) ≤ normSqI p * (Mdot * Mdot) :=
    int_le_of_mul_le_mul_right hx_pos h3
  -- Step 6: Multiply by `R2_den > 0` and substitute `normSqI p * R2_den ≤ R2_num * det²`
  have h5 : normSqI x * R2_den * (det * det) ≤ R2_num * (Mdot * Mdot) * (det * det) := by
    have hmul := Int.mul_le_mul_of_nonneg_right h4 (Int.le_of_lt hR2_den)
    have hL : normSqI x * R2_den * (det * det) = normSqI x * (det * det) * R2_den := by
      rw [Int.mul_assoc, Int.mul_comm R2_den (det * det), ← Int.mul_assoc]
    have hmid : normSqI p * (Mdot * Mdot) * R2_den = (normSqI p * R2_den) * (Mdot * Mdot) := by
      rw [Int.mul_assoc, Int.mul_comm (Mdot * Mdot) R2_den, ← Int.mul_assoc]
    have hsub := Int.mul_le_mul_of_nonneg_right hpolar_rad hMdot2_nonneg
    have hR : R2_num * (det * det) * (Mdot * Mdot) = R2_num * (Mdot * Mdot) * (det * det) := by
      rw [Int.mul_assoc, Int.mul_comm (det * det) (Mdot * Mdot), ← Int.mul_assoc]
    rw [hL, ← hR]
    exact Int.le_trans hmul (hmid ▸ hsub)
  -- Cancel `det² > 0`!
  have h6 : normSqI x * R2_den ≤ R2_num * (Mdot * Mdot) :=
    int_le_of_mul_le_mul_right hdet2_pos h5
  -- Step 7: Multiply by `normSqI vStar ≤ U2`!
  have hv_le_U2 : normSqI vStar ≤ U2 := hv_norm vStar hvStar_mem
  have hv_nonneg : 0 ≤ normSqI vStar := normSqI_nonneg vStar
  have hRM_nonneg : 0 ≤ R2_num * (Mdot * Mdot) := Int.mul_nonneg (Int.le_of_lt hR2_num) hMdot2_nonneg
  have h7 : normSqI x * normSqI vStar * R2_den ≤ normSqI vStar * (R2_num * (Mdot * Mdot)) := by
    have hL : normSqI x * normSqI vStar * R2_den = normSqI vStar * (normSqI x * R2_den) := by
      rw [Int.mul_comm (normSqI x) (normSqI vStar), Int.mul_assoc]
    rw [hL]
    exact Int.mul_le_mul_of_nonneg_left h6 hv_nonneg
  have h8 : normSqI vStar * (R2_num * (Mdot * Mdot)) ≤ U2 * R2_num * (Mdot * Mdot) := by
    rw [Int.mul_assoc U2 R2_num (Mdot * Mdot)]
    exact Int.mul_le_mul_of_nonneg_right hv_le_U2 hRM_nonneg
  exact ⟨vStar, hvStar_mem, hMdot_nonneg, Int.le_trans h7 h8⟩

/-- Concrete certified S^3 cross-polytope (`D=4, N=8`, matching `cov4_N8_cert.json`) facet:
    Vertices `e0, e1, e2, e3` (`U2 = 1`), polar vector `p = (1, 1, 1, 1)` (`det = 1`, `‖p‖² = 4`),
    certifying `cos²(ρ) ≥ 1 / 4` (`ρ ≤ 60°`) on the entire positive orthant cone! -/
theorem s3_cross_polytope_facet_cert
    (ls : List Int) (hlen : ls.length = 4)
    (hnonneg : ∀ l : Int, l ∈ ls → 0 ≤ l)
    (hx_pos : 0 < normSqI (linComb 4 ls [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])) :
    ∃ vStar : List Int, vStar ∈ [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] ∧
      0 ≤ dotI (linComb 4 ls [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) vStar ∧
      normSqI (linComb 4 ls [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) * normSqI vStar * 1 ≤
        1 * 4 * (dotI (linComb 4 ls [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) vStar *
          dotI (linComb 4 ls [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) vStar) := by
  exact polar_polytope_covering_bound 4 1 4 1 1 (by decide) (by decide) (by decide) (by decide)
    [1, 0, 0, 0] [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] [1, 1, 1, 1]
    rfl
    (by intro v hv
        rcases List.mem_cons.mp hv with rfl | hv1
        · rfl
        · rcases List.mem_cons.mp hv1 with rfl | hv2
          · rfl
          · rcases List.mem_cons.mp hv2 with rfl | hv3
            · rfl
            · rcases List.mem_cons.mp hv3 with rfl | hv4
              · rfl
              · cases hv4)
    (by intro v hv
        rcases List.mem_cons.mp hv with rfl | hv1
        · decide
        · rcases List.mem_cons.mp hv1 with rfl | hv2
          · decide
          · rcases List.mem_cons.mp hv2 with rfl | hv3
            · decide
            · rcases List.mem_cons.mp hv3 with rfl | hv4
              · decide
              · cases hv4)
    (by intro v hv
        rcases List.mem_cons.mp hv with rfl | hv1
        · rfl
        · rcases List.mem_cons.mp hv1 with rfl | hv2
          · rfl
          · rcases List.mem_cons.mp hv2 with rfl | hv3
            · rfl
            · rcases List.mem_cons.mp hv3 with rfl | hv4
              · rfl
              · cases hv4)
    (by decide)
    ls hlen hnonneg hx_pos

/-! ### Axiom Audit -/
#print axioms covering_volume_lower_bound
#print axioms exists_uncovered_voronoi_hole
#print axioms abstract_voronoi_hole_obstruction
#print axioms cauchy_schwarz_int
#print axioms polar_polytope_covering_bound
#print axioms s3_cross_polytope_facet_cert

end CoverTTC.SphericalBlindSpot
