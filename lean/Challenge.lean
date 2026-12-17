import CoverTTC

/-!
# The Theorems of Cover-TTC, Restated, and Their Axioms (`Challenge.lean`)

`lake build` builds this file. Structured after the Palomar / minimal-import `Challenge.lean`
convention (Pure `Init`-only Lean 4.37.0, `0` Mathlib):
- Each definitional `example` shows by `rfl` or `Iff.rfl` how every predicate and objective
  used by the main theorems unfolds into primitive Lean `Init` types (`Nat`, `Int`, `Bool`,
  `Fin`, `List`, `Option`).
- Each theorem `example` restates all `21` audited theorems spanning the four core paper
  theorem families (`T1`–`T4`) with their full un-abbreviated types.
- Every `#guard_msgs` block fails the build unless every audited theorem depends strictly on
  a subset of `{propext, Quot.sound}` (`0` `Classical.choice`, `0` `sorryAx`,
  `0` `Lean.ofReduceBool`, `0` `Lean.trustCompiler`, `0` custom axioms).
-/

namespace CoverTTC.Challenge

/-! ## Theorem Family T1: Sharp Gonzalez 2-Approximation & Deterministic Basin Hitting -/

section T1
open CoverTTC.MetricCovering

/-! ### T1 Definitions (Definitional Unfolding Checks) -/

example {n : Nat} (M : FinMetricSpace n) (c0 x : Fin n) :
    distToSet M c0 [] x = M.d x c0 := rfl

example {n : Nat} (M : FinMetricSpace n) (c0 c x : Fin n) (cs : List (Fin n)) :
    distToSet M c0 (c :: cs) x = min (M.d x c) (distToSet M c0 cs x) := rfl

example {n : Nat} (M : FinMetricSpace n) (c0 : Fin n) (cs : List (Fin n)) :
    coveringRadius M c0 cs [] = 0 := rfl

example {n : Nat} (M : FinMetricSpace n) (c0 x : Fin n) (cs xs : List (Fin n)) :
    coveringRadius M c0 cs (x :: xs) =
      max (distToSet M c0 cs x) (coveringRadius M c0 cs xs) := rfl

example {n : Nat} (M : FinMetricSpace n) (p0 c0 : Fin n) (ps : List (Fin n)) :
    gonzalezExtra M p0 ps c0 0 = [] := rfl

example {n : Nat} (M : FinMetricSpace n) (p0 c0 : Fin n) (ps : List (Fin n)) (steps : Nat) :
    gonzalezExtra M p0 ps c0 (steps + 1) =
      argmaxDist M c0 (gonzalezExtra M p0 ps c0 steps) p0 ps ::
        gonzalezExtra M p0 ps c0 steps := rfl

/-! ### T1 Headline Theorem Restatements -/

example {k : Nat} (f : Fin (k + 1) → Fin k) :
    ∃ i j : Fin (k + 1), i.val < j.val ∧ f i = f j :=
  fin_pigeonhole f

example {n : Nat} (M : FinMetricSpace n)
    (p0 : Fin n) (ps : List (Fin n)) (c0 : Fin n) (hc0 : c0 ∈ p0 :: ps)
    (steps : Nat) (o0 : Fin n) (os : List (Fin n)) (hos : os.length = steps) :
    coveringRadius M c0 (gonzalezExtra M p0 ps c0 steps) (p0 :: ps) ≤
      2 * coveringRadius M o0 os (p0 :: ps) :=
  gonzalez_two_approx M p0 ps c0 hc0 steps o0 os hos

example {n : Nat} (M : FinMetricSpace n)
    (c0 : Fin n) (cs pts : List (Fin n)) (zStar : Fin n) (r0 : Nat)
    (hz : zStar ∈ pts)
    (hcov : coveringRadius M c0 cs pts ≤ r0) :
    ∃ c : Fin n, c ∈ c0 :: cs ∧ M.d c zStar ≤ r0 :=
  deterministic_basin_hit M c0 cs pts zStar r0 hz hcov

example {n : Nat} (M : FinMetricSpace n)
    (p0 : Fin n) (ps : List (Fin n)) (c0 : Fin n) (hc0 : c0 ∈ p0 :: ps)
    (steps : Nat) (o0 : Fin n) (os : List (Fin n)) (hos : os.length = steps)
    (zStar : Fin n) (r0 : Nat)
    (hz : zStar ∈ p0 :: ps)
    (hopt : 2 * coveringRadius M o0 os (p0 :: ps) ≤ r0) :
    ∃ c : Fin n, c ∈ c0 :: gonzalezExtra M p0 ps c0 steps ∧ M.d c zStar ≤ r0 :=
  gonzalez_deterministic_basin_hit M p0 ps c0 hc0 steps o0 os hos zStar r0 hz hopt

example :
    let pts : List (Fin 3) := [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩]
    let c0 : Fin 3 := ⟨0, by decide⟩
    let o0 : Fin 3 := ⟨1, by decide⟩
    coveringRadius line3Metric c0 (gonzalezExtra line3Metric c0 [⟨1, by decide⟩, ⟨2, by decide⟩] c0 0) pts =
      2 * coveringRadius line3Metric o0 [] pts :=
  gonzalez_two_approx_sharp

end T1

/-! ## Theorem Family T2: Support-Gate Anti-Trash Dominance & Plesnik Weighted 2-Approximation -/

section T2
open CoverTTC.SupportGateDominance

/-! ### T2 Definitions (Definitional Unfolding Checks) -/

example {n : Nat} (q : Fin n → Nat) (tau : Nat) :
    plausibleSupport q tau [] = [] := rfl

example {n : Nat} (q : Fin n → Nat) (tau : Nat) :
    trashCount q tau [] = 0 := rfl

example {n : Nat} (q : Fin n → Nat) (tau : Nat) (c : Fin n) (cs : List (Fin n)) :
    trashCount q tau (c :: cs) =
      (match Nat.decLt (q c) tau with | isTrue _ => 1 | isFalse _ => 0) +
        trashCount q tau cs := rfl

example {n : Nat} (M : FinMetricSpace n) (q : Fin n → Nat) (tau : Nat)
    (pts : List (Fin n)) (c0 : Fin n) (steps : Nat) :
    supportGatedExtra M q tau pts c0 steps =
      gonzalezExtra M c0 (plausibleSupport q tau pts) c0 steps := rfl

example {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat) (thresh : Nat) (x : Fin n) :
    isUncovered M w thresh [] x = true := rfl

example {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat) (thresh : Nat)
    (c0 x : Fin n) (cs : List (Fin n)) :
    isUncovered M w thresh (c0 :: cs) x =
      decide (thresh < w x * distToSet M c0 cs x) := rfl

example {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat) (thresh : Nat)
    (pts : List (Fin n)) :
    plesnikRun M w thresh pts 0 = [] := rfl

example {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat) (thresh : Nat)
    (pts : List (Fin n)) (k : Nat) :
    plesnikRun M w thresh pts (k + 1) =
      plesnikStep M w thresh pts (plesnikRun M w thresh pts k) := rfl

/-! ### T2 Headline Theorem Restatements -/

example {n : Nat} (M : FinMetricSpace n) (q : Fin n → Nat) (tau : Nat)
    (pts : List (Fin n)) (c0 : Fin n) (hc0 : tau ≤ q c0) (steps : Nat) :
    trashCount q tau (c0 :: supportGatedExtra M q tau pts c0 steps) = 0 :=
  supportGated_zero_trash M q tau pts c0 hc0 steps

example :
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
    distToSet antiTrashMetric p0 gated zStar = 0 :=
  antiTrash_dominance

example {n : Nat} (M : FinMetricSpace n) (w : Fin n → Nat)
    (r : Nat) (pts : List (Fin n)) (o0 : Fin n) (os : List (Fin n))
    (hopt : ∀ x : Fin n, x ∈ pts → w x * distToSet M o0 os x ≤ r) :
    let k := os.length + 1
    let S := plesnikRun M w (2 * r) pts k
    S.length ≤ k ∧
    ∀ x : Fin n, x ∈ pts → isUncovered M w (2 * r) S x = false :=
  plesnik_weighted_two_approx M w r pts o0 os hopt

end T2

/-! ## Theorem Family T3: Exact Rational Submodular Q-Cover & Universal Euler Bound -/

section T3
open CoverTTC.SubmodularQCover

/-! ### T3 Definitions (Definitional Unfolding Checks) -/

example (a b : NNRat) : NNRat.le a b ↔ a.num * b.den ≤ b.num * a.den := Iff.rfl

example (a b : NNRat) : NNRat.eq a b ↔ a.num * b.den = b.num * a.den := Iff.rfl

example (a b : UnitRat) : UnitRat.le a b ↔ a.num * b.den ≤ b.num * a.den := Iff.rfl

example {n : Nat} (κ : Fin n → Fin n → UnitRat) (x : Fin n) :
    missProb κ [] x = UnitRat.one := rfl

example {n : Nat} (κ : Fin n → Fin n → UnitRat) (c x : Fin n) (cs : List (Fin n)) :
    missProb κ (c :: cs) x = UnitRat.mul (UnitRat.comp (κ x c)) (missProb κ cs x) := rfl

example {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat) (S : List (Fin n)) :
    F w κ [] S = NNRat.zero := rfl

example {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (x : Fin n) (xs S : List (Fin n)) :
    F w κ (x :: xs) S =
      NNRat.add (NNRat.mul (w x) (NNRat.ofUnit (UnitRat.comp (missProb κ S x))))
        (F w κ xs S) := rfl

example {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (S : List (Fin n)) (u : Fin n) :
    gain w κ [] S u = NNRat.zero := rfl

example {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (x u : Fin n) (xs S : List (Fin n)) :
    gain w κ (x :: xs) S u =
      NNRat.add
        (NNRat.mul (w x) (NNRat.mul (NNRat.ofUnit (missProb κ S x)) (NNRat.ofUnit (κ x u))))
        (gain w κ xs S u) := rfl

example {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts : List (Fin n)) (p0 : Fin n) (ps : List (Fin n)) :
    greedySelect w κ pts p0 ps 0 = [] := rfl

example {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts : List (Fin n)) (p0 : Fin n) (ps : List (Fin n)) (t : Nat) :
    greedySelect w κ pts p0 ps (t + 1) =
      argmaxGainAux w κ pts (greedySelect w κ pts p0 ps t) p0 ps ::
        greedySelect w κ pts p0 ps t := rfl

/-! ### T3 Headline Theorem Restatements -/

example {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts S : List (Fin n)) (u : Fin n) :
    NNRat.eq (F w κ pts (u :: S)) (NNRat.add (F w κ pts S) (gain w κ pts S u)) :=
  F_cons_eq_add_gain w κ pts S u

example {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts A B : List (Fin n)) (hnodup : A.Nodup) (hsub : ∀ c : Fin n, c ∈ A → c ∈ B) :
    NNRat.le (F w κ pts A) (F w κ pts B) :=
  F_monotone w κ pts A B hnodup hsub

example {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts A B : List (Fin n)) (u : Fin n)
    (hnodup : A.Nodup) (hsub : ∀ c : Fin n, c ∈ A → c ∈ B) :
    NNRat.le (gain w κ pts B u) (gain w κ pts A u) :=
  submodular_gain_antitone w κ pts A B u hnodup hsub

example {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts A B : List (Fin n)) (u : Fin n)
    (hnodup : A.Nodup) (hsub : ∀ c : Fin n, c ∈ A → c ∈ B) :
    NNRat.le (NNRat.add (F w κ pts (u :: B)) (F w κ pts A))
      (NNRat.add (F w κ pts B) (F w κ pts (u :: A))) :=
  submodular_crossing w κ pts A B u hnodup hsub

example {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts : List (Fin n)) (p0 : Fin n) (ps : List (Fin n))
    (Sstar : List (Fin n)) (k : Nat)
    (hk_pos : 0 < k) (hSstar_len : Sstar.length = k) (hSstar_nodup : Sstar.Nodup)
    (hSstar_sub : ∀ v : Fin n, v ∈ Sstar → v ∈ p0 :: ps) :
    NNRat.le
      (NNRat.mul (NNRat.ofNat (k ^ k - (k - 1) ^ k)) (F w κ pts Sstar))
      (NNRat.mul (NNRat.ofNat (k ^ k)) (F w κ pts (greedySelect w κ pts p0 ps k))) :=
  greedy_finite_k_bound w κ pts p0 ps Sstar k hk_pos hSstar_len hSstar_nodup hSstar_sub

example (k m : Nat) (hk : 0 < k) (hm : 0 < m) :
    (k - 1) ^ k * (m + 1) ^ m ≤ m ^ m * k ^ k :=
  euler_sandwich k m hk hm

example {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts : List (Fin n)) (p0 : Fin n) (ps : List (Fin n))
    (Sstar : List (Fin n)) (k m : Nat)
    (hk_pos : 0 < k) (hm_pos : 0 < m)
    (hSstar_len : Sstar.length = k) (hSstar_nodup : Sstar.Nodup)
    (hSstar_sub : ∀ v : Fin n, v ∈ Sstar → v ∈ p0 :: ps) :
    NNRat.le
      (NNRat.mul (NNRat.ofNat ((m + 1) ^ m - m ^ m)) (F w κ pts Sstar))
      (NNRat.mul (NNRat.ofNat ((m + 1) ^ m)) (F w κ pts (greedySelect w κ pts p0 ps k))) :=
  greedy_universal_euler_bound w κ pts p0 ps Sstar k m hk_pos hm_pos hSstar_len hSstar_nodup hSstar_sub

end T3

/-! ## Theorem Family T4: Spherical Blind-Spot Obstructions & Polar Polytope Bridge -/

section T4
open CoverTTC.SphericalBlindSpot

/-! ### T4 Definitions (Definitional Unfolding Checks) -/

example {α : Type} (μ : α → Nat) : totalMeasure μ [] = 0 := rfl

example {α : Type} (μ : α → Nat) (ω : α) (rest : List α) :
    totalMeasure μ (ω :: rest) = μ ω + totalMeasure μ rest := rfl

example {α : Type} (μ : α → Nat) (cap : α → Bool) : capMeasure μ cap [] = 0 := rfl

example {α : Type} (μ : α → Nat) (cap : α → Bool) (ω : α) (rest : List α) :
    capMeasure μ cap (ω :: rest) =
      (match cap ω with | true => μ ω | false => 0) + capMeasure μ cap rest := rfl

example {α : Type} (ω : α) : unionCap ([] : List (α → Bool)) ω = false := rfl

example {α : Type} (c : α → Bool) (cs : List (α → Bool)) (ω : α) :
    unionCap (c :: cs) ω = (c ω || unionCap cs ω) := rfl

example (a b : Int) (us vs : List Int) :
    dotI (a :: us) (b :: vs) = a * b + dotI us vs := rfl

example (u : List Int) : normSqI u = dotI u u := rfl

example (D : Nat) (l : Int) (ls : List Int) (v : List Int) (vs : List (List Int)) :
    linComb D (l :: ls) (v :: vs) = addVec (scaleVec l v) (linComb D ls vs) := rfl

/-! ### T4 Headline Theorem Restatements -/

example {α : Type} (μ : α → Nat) (Ω : List α)
    (caps : List (α → Bool)) (sigmaNum : Nat)
    (hcap : ∀ c : α → Bool, c ∈ caps → capMeasure μ c Ω ≤ sigmaNum)
    (hcov : ∀ ω : α, ω ∈ Ω → unionCap caps ω = true) :
    totalMeasure μ Ω ≤ caps.length * sigmaNum :=
  covering_volume_lower_bound μ Ω caps sigmaNum hcap hcov

example {α : Type} (μ : α → Nat) (Ω : List α)
    (caps : List (α → Bool)) (sigmaNum : Nat)
    (hcap : ∀ c : α → Bool, c ∈ caps → capMeasure μ c Ω ≤ sigmaNum)
    (hunder : caps.length * sigmaNum < totalMeasure μ Ω) :
    ∃ ω : α, ω ∈ Ω ∧ 0 < μ ω ∧ unionCap caps ω = false :=
  exists_uncovered_voronoi_hole μ Ω caps sigmaNum hcap hunder

example {X : Type} (S : AbstractSphereMeasure X)
    (N : Nat) (cap : Fin N → X → Prop) (sigmaNum : Nat)
    (hcap : ∀ i : Fin N, S.vol (cap i) ≤ sigmaNum)
    (hunder : N * sigmaNum < S.totalVol) :
    ¬ (∀ x : X, ∃ i : Fin N, cap i x) :=
  abstract_voronoi_hole_obstruction S N cap sigmaNum hcap hunder

example (u v : List Int) (hlen : u.length = v.length) :
    dotI u v * dotI u v ≤ normSqI u * normSqI v :=
  cauchy_schwarz_int u v hlen

example (D : Nat) (U2 R2_num R2_den det : Int)
    (hU2 : 0 < U2) (hR2_num : 0 < R2_num) (hR2_den : 0 < R2_den) (hdet : 0 < det)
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
        U2 * R2_num * (dotI (linComb D ls (v0 :: vs)) vStar * dotI (linComb D ls (v0 :: vs)) vStar) :=
  polar_polytope_covering_bound D U2 R2_num R2_den det hU2 hR2_num hR2_den hdet
    v0 vs p hp_dim hv_dim hv_norm hpolar_eq hpolar_rad ls hlen hlam_nonneg hx_pos

example (ls : List Int) (hlen : ls.length = 4)
    (hnonneg : ∀ l : Int, l ∈ ls → 0 ≤ l)
    (hx_pos : 0 < normSqI (linComb 4 ls [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])) :
    ∃ vStar : List Int, vStar ∈ [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] ∧
      0 ≤ dotI (linComb 4 ls [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) vStar ∧
      normSqI (linComb 4 ls [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) * normSqI vStar * 1 ≤
        1 * 4 * (dotI (linComb 4 ls [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) vStar *
          dotI (linComb 4 ls [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) vStar) :=
  s3_cross_polytope_facet_cert ls hlen hnonneg hx_pos

end T4

/-! ## Strict Constructive Axiom Pinning (`⊆ {propext, Quot.sound}`, `0 Classical.choice`) -/

/-- info: 'CoverTTC.MetricCovering.fin_pigeonhole' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.MetricCovering.fin_pigeonhole

/-- info: 'CoverTTC.MetricCovering.gonzalez_two_approx' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.MetricCovering.gonzalez_two_approx

/-- info: 'CoverTTC.MetricCovering.deterministic_basin_hit' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.MetricCovering.deterministic_basin_hit

/-- info: 'CoverTTC.MetricCovering.gonzalez_deterministic_basin_hit' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.MetricCovering.gonzalez_deterministic_basin_hit

/-- info: 'CoverTTC.MetricCovering.gonzalez_two_approx_sharp' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.MetricCovering.gonzalez_two_approx_sharp

/-- info: 'CoverTTC.SupportGateDominance.supportGated_zero_trash' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.SupportGateDominance.supportGated_zero_trash

/-- info: 'CoverTTC.SupportGateDominance.antiTrash_dominance' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.SupportGateDominance.antiTrash_dominance

/-- info: 'CoverTTC.SupportGateDominance.plesnik_weighted_two_approx' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.SupportGateDominance.plesnik_weighted_two_approx

/-- info: 'CoverTTC.SubmodularQCover.F_cons_eq_add_gain' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.SubmodularQCover.F_cons_eq_add_gain

/-- info: 'CoverTTC.SubmodularQCover.F_monotone' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.SubmodularQCover.F_monotone

/-- info: 'CoverTTC.SubmodularQCover.submodular_gain_antitone' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.SubmodularQCover.submodular_gain_antitone

/-- info: 'CoverTTC.SubmodularQCover.submodular_crossing' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.SubmodularQCover.submodular_crossing

/-- info: 'CoverTTC.SubmodularQCover.greedy_finite_k_bound' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.SubmodularQCover.greedy_finite_k_bound

/-- info: 'CoverTTC.SubmodularQCover.euler_sandwich' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.SubmodularQCover.euler_sandwich

/-- info: 'CoverTTC.SubmodularQCover.greedy_universal_euler_bound' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.SubmodularQCover.greedy_universal_euler_bound

/-- info: 'CoverTTC.SphericalBlindSpot.covering_volume_lower_bound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.SphericalBlindSpot.covering_volume_lower_bound

/-- info: 'CoverTTC.SphericalBlindSpot.exists_uncovered_voronoi_hole' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.SphericalBlindSpot.exists_uncovered_voronoi_hole

/-- info: 'CoverTTC.SphericalBlindSpot.abstract_voronoi_hole_obstruction' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.SphericalBlindSpot.abstract_voronoi_hole_obstruction

/-- info: 'CoverTTC.SphericalBlindSpot.cauchy_schwarz_int' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.SphericalBlindSpot.cauchy_schwarz_int

/-- info: 'CoverTTC.SphericalBlindSpot.polar_polytope_covering_bound' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.SphericalBlindSpot.polar_polytope_covering_bound

/-- info: 'CoverTTC.SphericalBlindSpot.s3_cross_polytope_facet_cert' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CoverTTC.SphericalBlindSpot.s3_cross_polytope_facet_cert

end CoverTTC.Challenge
