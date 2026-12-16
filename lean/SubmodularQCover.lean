/-
  SubmodularQCover.lean — Pillar I (T3) of Cover-TTC
  Pure Init-only Lean 4.37.0 formalization (0 Mathlib, 0 sorryAx, 0 native_decide,
  0 grind, 0 Classical.choice; #print axioms ⊆ {propext, Quot.sound}).

  Proves over exact nonnegative rationals (`NNRat`, `UnitRat` in [0, 1], 0 float axioms):
  1. Exact telescoping identity: `F(u :: S) = F(S) + gain(S, u)`.
  2. Exact monotonicity (`T3a`): for `Nodup` subset `A ⊆ B`, `F(A) ≤ F(B)`.
  3. Exact submodularity / diminishing returns (`T3b`): for `Nodup` subset `A ⊆ B`,
     `gain(B, u) ≤ gain(A, u)` and `F(u :: B) + F(A) ≤ F(B) + F(u :: A)`.
  4. Executable greedy maximization (`greedySelect`) and exact finite-k Nemhauser-Wolsey-Fisher
     bound (`T3c`): `k^k * F(S_k) ≥ (k^k - (k - 1)^k) * F(S*)`, i.e.,
     `F(S_k) ≥ (1 - (1 - 1/k)^k) * F(S*)`.
  5. Universal Euler lower bound (`T3d`): for EVERY `k ≥ 1` and EVERY `m ≥ 1`,
     `(k - 1)^k * (m + 1)^m ≤ k^k * m^m` (equivalently `(1 - 1/k)^k ≤ 1 / (1 + 1/m)^m`,
     whose infimum over `m` is `1/e`), yielding
     `F(S_k) ≥ (1 - 1 / (1 + 1/m)^m) * F(S*)` for all `m ≥ 1` (`1 - 1/e` limit).
-/

namespace CoverTTC.SubmodularQCover

/-! ### Part 1: Exact Nonnegative Rationals (`NNRat`) and Unit Rationals (`UnitRat` in `[0, 1]`) -/

/-- Exact nonnegative rational number `num / den` with `den > 0`. -/
structure NNRat where
  num : Nat
  den : Nat
  den_pos : 0 < den

/-- Exact rational number in `[0, 1]`: `num / den` with `num ≤ den` and `den > 0`. -/
structure UnitRat where
  num : Nat
  den : Nat
  num_le_den : num ≤ den
  den_pos : 0 < den

namespace NNRat

def zero : NNRat := ⟨0, 1, Nat.zero_lt_one⟩
def one : NNRat := ⟨1, 1, Nat.zero_lt_one⟩
def ofNat (m : Nat) : NNRat := ⟨m, 1, Nat.zero_lt_one⟩
def ofUnit (u : UnitRat) : NNRat := ⟨u.num, u.den, u.den_pos⟩

def add (a b : NNRat) : NNRat :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def mul (a b : NNRat) : NNRat :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

/-- Cross-multiplied order `a ≤ b` (`a.num * b.den ≤ b.num * a.den`). -/
def le (a b : NNRat) : Prop := a.num * b.den ≤ b.num * a.den

/-- Cross-multiplied equality `a ≈ b` (`a.num * b.den = b.num * a.den`). -/
def eq (a b : NNRat) : Prop := a.num * b.den = b.num * a.den

theorem le_refl (a : NNRat) : le a a := Nat.le_refl _

theorem le_of_eq {a b : NNRat} (h : eq a b) : le a b := Nat.le_of_eq h

theorem eq_symm {a b : NNRat} (h : eq a b) : eq b a := h.symm

theorem eq_refl (a : NNRat) : eq a a := rfl

theorem le_trans {a b c : NNRat} (hab : le a b) (hbc : le b c) : le a c := by
  unfold le at hab hbc ⊢
  have h1 : a.num * b.den * c.den ≤ b.num * a.den * c.den :=
    Nat.mul_le_mul_right c.den hab
  have h2 : b.num * c.den * a.den ≤ c.num * b.den * a.den :=
    Nat.mul_le_mul_right a.den hbc
  have hmid : b.num * a.den * c.den = b.num * c.den * a.den := by
    rw [Nat.mul_assoc, Nat.mul_comm a.den c.den, ← Nat.mul_assoc]
  have h3 : a.num * c.den * b.den ≤ c.num * a.den * b.den := by
    have hL : a.num * c.den * b.den = a.num * b.den * c.den := by
      rw [Nat.mul_assoc, Nat.mul_comm c.den b.den, ← Nat.mul_assoc]
    have hR : c.num * a.den * b.den = c.num * b.den * a.den := by
      rw [Nat.mul_assoc, Nat.mul_comm a.den b.den, ← Nat.mul_assoc]
    rw [hL, hR]
    exact Nat.le_trans h1 (hmid ▸ h2)
  exact Nat.le_of_mul_le_mul_right h3 b.den_pos

theorem eq_trans {a b c : NNRat} (hab : eq a b) (hbc : eq b c) : eq a c :=
  Nat.le_antisymm (le_trans (le_of_eq hab) (le_of_eq hbc))
    (le_trans (le_of_eq hbc.symm) (le_of_eq hab.symm))

theorem zero_le (a : NNRat) : le zero a := by
  unfold le zero; dsimp only; rw [Nat.zero_mul]; exact Nat.zero_le _

theorem add_zero_eq (a : NNRat) : eq (add a zero) a := by
  unfold eq add zero; dsimp only; simp

theorem add_comm_eq (a b : NNRat) : eq (add a b) (add b a) := by
  unfold eq add; dsimp only
  rw [Nat.add_comm (a.num * b.den) (b.num * a.den)]
  rw [Nat.mul_comm a.den b.den]

theorem add_assoc_eq (a b c : NNRat) : eq (add (add a b) c) (add a (add b c)) := by
  unfold eq add; dsimp only
  have hL : (a.num * b.den + b.num * a.den) * c.den + c.num * (a.den * b.den) =
      a.num * (b.den * c.den) + (b.num * c.den + c.num * b.den) * a.den := by
    rw [Nat.add_mul, Nat.add_mul, Nat.mul_assoc a.num b.den c.den]
    rw [Nat.mul_assoc b.num a.den c.den, Nat.mul_comm a.den c.den, ← Nat.mul_assoc b.num c.den a.den]
    rw [Nat.mul_comm a.den b.den, ← Nat.mul_assoc c.num b.den a.den]
    rw [Nat.add_assoc]
  have hD : a.den * b.den * c.den = a.den * (b.den * c.den) := Nat.mul_assoc _ _ _
  rw [hL, hD]

theorem add_le_add {a b c d : NNRat} (hab : le a b) (hcd : le c d) :
    le (add a c) (add b d) := by
  unfold le at hab hcd ⊢
  unfold add; dsimp only
  have hL : (a.num * c.den + c.num * a.den) * (b.den * d.den) =
      (a.num * b.den) * (c.den * d.den) + (c.num * d.den) * (a.den * b.den) := by
    rw [Nat.add_mul]
    have t1 : a.num * c.den * (b.den * d.den) = a.num * b.den * (c.den * d.den) := by
      rw [Nat.mul_assoc, Nat.mul_left_comm c.den b.den d.den, ← Nat.mul_assoc]
    have t2 : c.num * a.den * (b.den * d.den) = c.num * d.den * (a.den * b.den) := by
      rw [Nat.mul_assoc, Nat.mul_comm b.den d.den, Nat.mul_left_comm a.den d.den b.den, ← Nat.mul_assoc]
    rw [t1, t2]
  have hR : (b.num * d.den + d.num * b.den) * (a.den * c.den) =
      (b.num * a.den) * (c.den * d.den) + (d.num * c.den) * (a.den * b.den) := by
    rw [Nat.add_mul]
    have t1 : b.num * d.den * (a.den * c.den) = b.num * a.den * (c.den * d.den) := by
      rw [Nat.mul_assoc, Nat.mul_left_comm d.den a.den c.den, Nat.mul_comm d.den c.den, ← Nat.mul_assoc]
    have t2 : d.num * b.den * (a.den * c.den) = d.num * c.den * (a.den * b.den) := by
      rw [Nat.mul_assoc, Nat.mul_comm a.den c.den, Nat.mul_left_comm b.den c.den a.den,
          Nat.mul_comm b.den a.den, ← Nat.mul_assoc]
    rw [t1, t2]
  rw [hL, hR]
  exact Nat.add_le_add (Nat.mul_le_mul_right _ hab) (Nat.mul_le_mul_right _ hcd)

theorem add_eq_add {a b c d : NNRat} (hab : eq a b) (hcd : eq c d) :
    eq (add a c) (add b d) :=
  Nat.le_antisymm (add_le_add (le_of_eq hab) (le_of_eq hcd))
    (add_le_add (le_of_eq hab.symm) (le_of_eq hcd.symm))

theorem mul_le_mul {a b c d : NNRat} (hab : le a b) (hcd : le c d) :
    le (mul a c) (mul b d) := by
  unfold le at hab hcd ⊢
  unfold mul; dsimp only
  have hL : a.num * c.num * (b.den * d.den) = (a.num * b.den) * (c.num * d.den) := by
    rw [Nat.mul_assoc, Nat.mul_left_comm c.num b.den d.den, ← Nat.mul_assoc]
  have hR : b.num * d.num * (a.den * c.den) = (b.num * a.den) * (d.num * c.den) := by
    rw [Nat.mul_assoc, Nat.mul_left_comm d.num a.den c.den, ← Nat.mul_assoc]
  rw [hL, hR]
  exact Nat.mul_le_mul hab hcd

theorem mul_eq_mul {a b c d : NNRat} (hab : eq a b) (hcd : eq c d) :
    eq (mul a c) (mul b d) :=
  Nat.le_antisymm (mul_le_mul (le_of_eq hab) (le_of_eq hcd))
    (mul_le_mul (le_of_eq hab.symm) (le_of_eq hcd.symm))

theorem mul_add_left_eq (a b c : NNRat) : eq (mul a (add b c)) (add (mul a b) (mul a c)) := by
  unfold eq mul add; dsimp only
  rw [Nat.mul_add, Nat.add_mul, Nat.add_mul]
  have h1 : a.num * (b.num * c.den) * (a.den * b.den * (a.den * c.den)) =
      a.num * b.num * (a.den * c.den) * (a.den * (b.den * c.den)) := by
    have l1 : a.num * (b.num * c.den) = a.num * b.num * c.den := (Nat.mul_assoc _ _ _).symm
    rw [l1]
    have r1 : a.den * b.den * (a.den * c.den) = (a.den * c.den) * (a.den * b.den) := Nat.mul_comm _ _
    rw [r1]
    rw [Nat.mul_assoc (a.num * b.num) c.den _]
    rw [Nat.mul_left_comm c.den (a.den * c.den) (a.den * b.den)]
    rw [← Nat.mul_assoc (a.num * b.num) (a.den * c.den) _]
    congr 1
    rw [Nat.mul_comm c.den (a.den * b.den), Nat.mul_assoc]
  have h2 : a.num * (c.num * b.den) * (a.den * b.den * (a.den * c.den)) =
      a.num * c.num * (a.den * b.den) * (a.den * (b.den * c.den)) := by
    have l1 : a.num * (c.num * b.den) = a.num * c.num * b.den := (Nat.mul_assoc _ _ _).symm
    rw [l1]
    rw [Nat.mul_assoc (a.num * c.num) b.den _]
    rw [Nat.mul_left_comm b.den (a.den * b.den) (a.den * c.den)]
    rw [← Nat.mul_assoc (a.num * c.num) (a.den * b.den) _]
    congr 1
    rw [Nat.mul_left_comm b.den a.den c.den]
  rw [h1, h2]

theorem ofNat_add_mul_eq (p q : Nat) (x : NNRat) :
    eq (mul (ofNat (p + q)) x) (add (mul (ofNat p) x) (mul (ofNat q) x)) := by
  unfold eq mul add ofNat; dsimp only
  simp only [Nat.one_mul]
  rw [Nat.add_mul, Nat.add_mul, Nat.add_mul]
  have h1 : p * x.num * (x.den * x.den) = p * x.num * x.den * x.den := (Nat.mul_assoc _ _ _).symm
  have h2 : q * x.num * (x.den * x.den) = q * x.num * x.den * x.den := (Nat.mul_assoc _ _ _).symm
  rw [h1, h2]

theorem ofNat_mul_assoc_eq (p q : Nat) (x : NNRat) :
    eq (mul (ofNat p) (mul (ofNat q) x)) (mul (ofNat (p * q)) x) := by
  unfold eq mul ofNat; dsimp only
  simp only [Nat.one_mul, Nat.mul_assoc]

theorem ofNat_one_mul_eq (x : NNRat) : eq (mul (ofNat 1) x) x := by
  unfold eq mul ofNat; dsimp only; simp

theorem ofNat_zero_mul_eq (x : NNRat) : eq (mul (ofNat 0) x) zero := by
  unfold eq mul ofNat zero; dsimp only; simp

end NNRat

namespace UnitRat

def one : UnitRat := ⟨1, 1, Nat.le_refl 1, Nat.zero_lt_one⟩

def comp (u : UnitRat) : UnitRat :=
  ⟨u.den - u.num, u.den, Nat.sub_le u.den u.num, u.den_pos⟩

def mul (a b : UnitRat) : UnitRat :=
  ⟨a.num * b.num, a.den * b.den,
   Nat.mul_le_mul a.num_le_den b.num_le_den,
   Nat.mul_pos a.den_pos b.den_pos⟩

def le (a b : UnitRat) : Prop := a.num * b.den ≤ b.num * a.den

theorem le_refl (a : UnitRat) : le a a := Nat.le_refl _

theorem le_one (a : UnitRat) : le a one := by
  unfold le one; dsimp only; simp only [Nat.mul_one, Nat.one_mul]; exact a.num_le_den

theorem mul_le_right (a b : UnitRat) : le (mul a b) b := by
  unfold le mul; dsimp only
  have h1 : a.num * b.num * b.den = a.num * (b.num * b.den) := Nat.mul_assoc _ _ _
  have h2 : b.num * (a.den * b.den) = a.den * (b.num * b.den) := Nat.mul_left_comm b.num a.den b.den
  rw [h1, h2]
  exact Nat.mul_le_mul_right _ a.num_le_den

theorem mul_le_mul_left (c : UnitRat) {a b : UnitRat} (h : le a b) : le (mul c a) (mul c b) := by
  unfold le at h ⊢
  unfold mul; dsimp only
  have hL : c.num * a.num * (c.den * b.den) = (c.num * c.den) * (a.num * b.den) := by
    rw [Nat.mul_assoc, Nat.mul_left_comm a.num c.den b.den, ← Nat.mul_assoc]
  have hR : c.num * b.num * (c.den * a.den) = (c.num * c.den) * (b.num * a.den) := by
    rw [Nat.mul_assoc, Nat.mul_left_comm b.num c.den a.den, ← Nat.mul_assoc]
  rw [hL, hR]
  exact Nat.mul_le_mul_left _ h

theorem comp_antitone {a b : UnitRat} (h : le a b) : le (comp b) (comp a) := by
  unfold le at h ⊢
  unfold comp; dsimp only
  rw [Nat.sub_mul, Nat.sub_mul]
  have h1 : b.den * a.den = a.den * b.den := Nat.mul_comm _ _
  rw [h1]
  exact Nat.sub_le_sub_left h (a.den * b.den)

/-- Fundamental telescoping identity for coverage probabilities in exact `Nat` arithmetic:
    `1 - (1 - k) * p = (1 - p) + p * k`. -/
theorem comp_mul_comp_eq (k p : UnitRat) :
    NNRat.eq (NNRat.ofUnit (comp (mul (comp k) p)))
      (NNRat.add (NNRat.ofUnit (comp p)) (NNRat.mul (NNRat.ofUnit p) (NNRat.ofUnit k))) := by
  unfold NNRat.eq NNRat.add NNRat.mul NNRat.ofUnit comp mul
  dsimp only
  have hnum_id : k.den * p.den - (k.den - k.num) * p.num =
      (p.den - p.num) * k.den + p.num * k.num := by
    have hsub1 : (k.den - k.num) * p.num = k.den * p.num - k.num * p.num :=
      Nat.sub_mul k.den k.num p.num
    have hle1 : k.num * p.num ≤ k.den * p.num := Nat.mul_le_mul_right p.num k.num_le_den
    have hle2 : k.den * p.num ≤ k.den * p.den := Nat.mul_le_mul_left k.den p.num_le_den
    have hsub2 : (p.den - p.num) * k.den = p.den * k.den - p.num * k.den :=
      Nat.sub_mul p.den p.num k.den
    have hcomm1 : p.den * k.den = k.den * p.den := Nat.mul_comm _ _
    have hcomm2 : p.num * k.den = k.den * p.num := Nat.mul_comm _ _
    have hcomm3 : p.num * k.num = k.num * p.num := Nat.mul_comm _ _
    rw [hsub1, hsub2, hcomm1, hcomm2, hcomm3]
    -- Show: `A - (B - C) = (A - B) + C` for `C ≤ B ≤ A`
    have hsub_add : ∀ A B C : Nat, C ≤ B → B ≤ A → A - (B - C) = (A - B) + C := by
      intro A B C hCB hBA
      have h2 : (A - B) + C + (B - C) = A := by
        rw [Nat.add_assoc, Nat.add_comm C (B - C), Nat.sub_add_cancel hCB, Nat.sub_add_cancel hBA]
      calc A - (B - C) = ((A - B) + C + (B - C)) - (B - C) := by rw [h2]
        _ = (A - B) + C := Nat.add_sub_cancel _ _
    exact hsub_add (k.den * p.den) (k.den * p.num) (k.num * p.num) hle1 hle2
  rw [hnum_id, Nat.add_mul, Nat.add_mul]
  have t1' : (p.den - p.num) * k.den * (p.den * (p.den * k.den)) =
      (p.den - p.num) * (p.den * k.den) * (k.den * p.den) := by
    calc (p.den - p.num) * k.den * (p.den * (p.den * k.den))
        = (p.den - p.num) * (k.den * (p.den * (p.den * k.den))) := Nat.mul_assoc _ _ _
      _ = (p.den - p.num) * ((k.den * p.den) * (p.den * k.den)) := by rw [← Nat.mul_assoc k.den p.den _]
      _ = (p.den - p.num) * ((p.den * k.den) * (k.den * p.den)) := by rw [Nat.mul_comm (k.den * p.den) (p.den * k.den)]
      _ = (p.den - p.num) * (p.den * k.den) * (k.den * p.den) := (Nat.mul_assoc _ _ _).symm
  have t2 : p.num * k.num * (p.den * (p.den * k.den)) =
      p.num * k.num * p.den * (k.den * p.den) := by
    rw [Nat.mul_assoc (p.num * k.num) p.den _, Nat.mul_comm p.den k.den]
  rw [t1', t2]

end UnitRat

/-! ### Part 2: Submodular Expected Basin Coverage Objective `F(S)` & Marginal Gain `gain(S, u)` -/

/-- Probability that candidate `x` is missed by ALL selected centers in `S`:
    `missProb κ S x = ∏_{c ∈ S} (1 - κ(x, c))`. -/
def missProb {n : Nat} (κ : Fin n → Fin n → UnitRat) : List (Fin n) → Fin n → UnitRat
  | [], _ => UnitRat.one
  | c :: cs, x => UnitRat.mul (UnitRat.comp (κ x c)) (missProb κ cs x)

/-- Exact Q-Cover objective: `F(S) = ∑_{x ∈ pts} w(x) * (1 - ∏_{c ∈ S} (1 - κ(x, c)))`. -/
def F {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts S : List (Fin n)) : NNRat :=
  match pts with
  | [] => NNRat.zero
  | x :: xs =>
    NNRat.add (NNRat.mul (w x) (NNRat.ofUnit (UnitRat.comp (missProb κ S x))))
      (F w κ xs S)

/-- Exact marginal gain of adding `u` to `S`:
    `gain(S, u) = ∑_{x ∈ pts} w(x) * missProb(S, x) * κ(x, u)`. -/
def gain {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts S : List (Fin n)) (u : Fin n) : NNRat :=
  match pts with
  | [] => NNRat.zero
  | x :: xs =>
    NNRat.add (NNRat.mul (w x) (NNRat.mul (NNRat.ofUnit (missProb κ S x)) (NNRat.ofUnit (κ x u))))
      (gain w κ xs S u)

/-- Exact telescoping identity: `F(u :: S) ≈ F(S) + gain(S, u)`. -/
theorem F_cons_eq_add_gain {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts S : List (Fin n)) (u : Fin n) :
    NNRat.eq (F w κ pts (u :: S)) (NNRat.add (F w κ pts S) (gain w κ pts S u)) := by
  induction pts with
  | nil =>
    show NNRat.eq NNRat.zero (NNRat.add NNRat.zero NNRat.zero)
    exact NNRat.eq_symm (NNRat.add_zero_eq NNRat.zero)
  | cons x xs ih =>
    show NNRat.eq
      (NNRat.add (NNRat.mul (w x) (NNRat.ofUnit (UnitRat.comp (UnitRat.mul (UnitRat.comp (κ x u)) (missProb κ S x)))))
        (F w κ xs (u :: S)))
      (NNRat.add
        (NNRat.add (NNRat.mul (w x) (NNRat.ofUnit (UnitRat.comp (missProb κ S x)))) (F w κ xs S))
        (NNRat.add (NNRat.mul (w x) (NNRat.mul (NNRat.ofUnit (missProb κ S x)) (NNRat.ofUnit (κ x u)))) (gain w κ xs S u)))
    have hterm : NNRat.eq
        (NNRat.mul (w x) (NNRat.ofUnit (UnitRat.comp (UnitRat.mul (UnitRat.comp (κ x u)) (missProb κ S x)))))
        (NNRat.add (NNRat.mul (w x) (NNRat.ofUnit (UnitRat.comp (missProb κ S x))))
          (NNRat.mul (w x) (NNRat.mul (NNRat.ofUnit (missProb κ S x)) (NNRat.ofUnit (κ x u))))) :=
      NNRat.eq_trans
        (NNRat.mul_eq_mul (NNRat.eq_refl (w x)) (UnitRat.comp_mul_comp_eq (κ x u) (missProb κ S x)))
        (NNRat.mul_add_left_eq (w x) _ _)
    have hsum := NNRat.add_eq_add hterm ih
    have hreassoc : ∀ (a1 b1 a2 b2 : NNRat),
        NNRat.eq (NNRat.add (NNRat.add a1 b1) (NNRat.add a2 b2))
          (NNRat.add (NNRat.add a1 a2) (NNRat.add b1 b2)) := by
      intro a1 b1 a2 b2
      have s1 := NNRat.add_assoc_eq a1 b1 (NNRat.add a2 b2)
      have s2 := NNRat.add_eq_add (NNRat.eq_refl a1)
        (NNRat.eq_trans (NNRat.eq_symm (NNRat.add_assoc_eq b1 a2 b2))
          (NNRat.eq_trans (NNRat.add_eq_add (NNRat.add_comm_eq b1 a2) (NNRat.eq_refl b2))
            (NNRat.add_assoc_eq a2 b1 b2)))
      have s3 := NNRat.eq_symm (NNRat.add_assoc_eq a1 a2 (NNRat.add b1 b2))
      exact NNRat.eq_trans s1 (NNRat.eq_trans s2 s3)
    exact NNRat.eq_trans hsum (hreassoc _ _ _ _)

/-! ### Part 3: Constructive List Split & `Nodup` Monotonicity / Submodularity (T3a & T3b) -/

/-- Constructive member split (no `Classical.choice`): if `a ∈ B`, return `B1, B2` with `B = B1 ++ a :: B2`. -/
def splitAtMem {n : Nat} (a : Fin n) : (B : List (Fin n)) → a ∈ B →
    { p : List (Fin n) × List (Fin n) // B = p.1 ++ a :: p.2 }
  | [], h => False.elim (by cases h)
  | b :: bs, h =>
    match Nat.decEq a.val b.val with
    | isTrue hval =>
      have hab : a = b := Fin.ext hval
      ⟨([], bs), by rw [hab]; rfl⟩
    | isFalse hne =>
      have hmem : a ∈ bs := by
        rcases List.mem_cons.mp h with heq | hr
        · exact False.elim (hne (congrArg Fin.val heq))
        · exact hr
      let ⟨⟨b1, b2⟩, heq⟩ := splitAtMem a bs hmem
      ⟨(b :: b1, b2), by rw [heq]; rfl⟩

theorem missProb_append_cons_le {n : Nat} (κ : Fin n → Fin n → UnitRat)
    (b1 b2 : List (Fin n)) (a x : Fin n) :
    UnitRat.le (missProb κ (b1 ++ a :: b2) x)
      (UnitRat.mul (UnitRat.comp (κ x a)) (missProb κ (b1 ++ b2) x)) := by
  induction b1 with
  | nil => exact UnitRat.le_refl _
  | cons b rest ih =>
    show UnitRat.le (UnitRat.mul (UnitRat.comp (κ x b)) (missProb κ (rest ++ a :: b2) x))
      (UnitRat.mul (UnitRat.comp (κ x a)) (UnitRat.mul (UnitRat.comp (κ x b)) (missProb κ (rest ++ b2) x)))
    have h1 := UnitRat.mul_le_mul_left (UnitRat.comp (κ x b)) ih
    have hswap : ∀ (u v r : UnitRat),
        UnitRat.le (UnitRat.mul u (UnitRat.mul v r)) (UnitRat.mul v (UnitRat.mul u r)) := by
      intro u v r
      unfold UnitRat.le UnitRat.mul; dsimp only
      have hL : u.num * (v.num * r.num) * (v.den * (u.den * r.den)) =
          v.num * (u.num * r.num) * (u.den * (v.den * r.den)) := by
        rw [Nat.mul_left_comm u.num v.num r.num]
        rw [Nat.mul_left_comm v.den u.den r.den]
      exact Nat.le_of_eq hL
    have hle_trans : ∀ {p q r : UnitRat}, UnitRat.le p q → UnitRat.le q r → UnitRat.le p r := by
      intro p q r hpq hqr
      exact NNRat.le_trans (a := NNRat.ofUnit p) (b := NNRat.ofUnit q) (c := NNRat.ofUnit r) hpq hqr
    exact hle_trans h1 (hswap (UnitRat.comp (κ x b)) (UnitRat.comp (κ x a)) (missProb κ (rest ++ b2) x))

/-- Exact miss-probability antotonicity for any `Nodup` subset `A ⊆ B`. -/
theorem missProb_le_of_nodup_subset {n : Nat} (κ : Fin n → Fin n → UnitRat)
    (A B : List (Fin n)) (hnodup : A.Nodup) (hsub : ∀ c : Fin n, c ∈ A → c ∈ B) (x : Fin n) :
    UnitRat.le (missProb κ B x) (missProb κ A x) := by
  induction A generalizing B with
  | nil => exact UnitRat.le_one _
  | cons a rest ih =>
    have ha_not_rest : a ∉ rest := (List.nodup_cons.mp hnodup).1
    have hrest_nodup : rest.Nodup := (List.nodup_cons.mp hnodup).2
    have haB : a ∈ B := hsub a (List.Mem.head _)
    let ⟨⟨b1, b2⟩, hBsplit⟩ := splitAtMem a B haB
    have hrest_sub : ∀ c : Fin n, c ∈ rest → c ∈ b1 ++ b2 := by
      intro c hc
      have hcB : c ∈ b1 ++ a :: b2 := hBsplit ▸ hsub c (List.Mem.tail _ hc)
      rcases List.mem_append.mp hcB with h1 | h2
      · exact List.mem_append_left b2 h1
      · rcases List.mem_cons.mp h2 with rfl | h2'
        · exact False.elim (ha_not_rest hc)
        · exact List.mem_append_right b1 h2'
    have hih := ih (b1 ++ b2) hrest_nodup hrest_sub
    have hstep1 : UnitRat.le (missProb κ B x)
        (UnitRat.mul (UnitRat.comp (κ x a)) (missProb κ (b1 ++ b2) x)) := by
      rw [hBsplit]
      exact missProb_append_cons_le κ b1 b2 a x
    have hstep2 : UnitRat.le
        (UnitRat.mul (UnitRat.comp (κ x a)) (missProb κ (b1 ++ b2) x))
        (UnitRat.mul (UnitRat.comp (κ x a)) (missProb κ rest x)) :=
      UnitRat.mul_le_mul_left (UnitRat.comp (κ x a)) hih
    exact NNRat.le_trans (a := NNRat.ofUnit (missProb κ B x))
      (b := NNRat.ofUnit (UnitRat.mul (UnitRat.comp (κ x a)) (missProb κ (b1 ++ b2) x)))
      (c := NNRat.ofUnit (missProb κ (a :: rest) x)) hstep1 hstep2

/-- **Theorem T3a (Exact Rational Monotonicity).**
    For any `Nodup` subset `A ⊆ B`, `F(A) ≤ F(B)`. -/
theorem F_monotone {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts A B : List (Fin n)) (hnodup : A.Nodup) (hsub : ∀ c : Fin n, c ∈ A → c ∈ B) :
    NNRat.le (F w κ pts A) (F w κ pts B) := by
  induction pts with
  | nil => exact NNRat.le_refl _
  | cons x xs ih =>
    unfold F
    have hmiss := missProb_le_of_nodup_subset κ A B hnodup hsub x
    have hcov : NNRat.le (NNRat.ofUnit (UnitRat.comp (missProb κ A x)))
        (NNRat.ofUnit (UnitRat.comp (missProb κ B x))) :=
      UnitRat.comp_antitone hmiss
    exact NNRat.add_le_add (NNRat.mul_le_mul (NNRat.le_refl (w x)) hcov) ih

/-- **Theorem T3b (Exact Rational Submodularity / Diminishing Marginal Returns).**
    For any `Nodup` subset `A ⊆ B` and candidate `u`, `gain(B, u) ≤ gain(A, u)`. -/
theorem submodular_gain_antitone {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts A B : List (Fin n)) (u : Fin n)
    (hnodup : A.Nodup) (hsub : ∀ c : Fin n, c ∈ A → c ∈ B) :
    NNRat.le (gain w κ pts B u) (gain w κ pts A u) := by
  induction pts with
  | nil => exact NNRat.le_refl _
  | cons x xs ih =>
    unfold gain
    have hmiss : NNRat.le (NNRat.ofUnit (missProb κ B x)) (NNRat.ofUnit (missProb κ A x)) :=
      missProb_le_of_nodup_subset κ A B hnodup hsub x
    have hterm := NNRat.mul_le_mul (NNRat.le_refl (w x))
      (NNRat.mul_le_mul hmiss (NNRat.le_refl (NNRat.ofUnit (κ x u))))
    exact NNRat.add_le_add hterm ih

/-- Equivalent crossing-form submodularity: `F(u :: B) + F(A) ≤ F(B) + F(u :: A)`. -/
theorem submodular_crossing {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts A B : List (Fin n)) (u : Fin n)
    (hnodup : A.Nodup) (hsub : ∀ c : Fin n, c ∈ A → c ∈ B) :
    NNRat.le (NNRat.add (F w κ pts (u :: B)) (F w κ pts A))
      (NNRat.add (F w κ pts B) (F w κ pts (u :: A))) := by
  have hB := F_cons_eq_add_gain w κ pts B u
  have hA := F_cons_eq_add_gain w κ pts A u
  have hgain := submodular_gain_antitone w κ pts A B u hnodup hsub
  have h1 : NNRat.le (NNRat.add (F w κ pts (u :: B)) (F w κ pts A))
      (NNRat.add (NNRat.add (F w κ pts B) (gain w κ pts B u)) (F w κ pts A)) :=
    NNRat.add_le_add (NNRat.le_of_eq hB) (NNRat.le_refl _)
  have h2 : NNRat.le (NNRat.add (NNRat.add (F w κ pts B) (gain w κ pts B u)) (F w κ pts A))
      (NNRat.add (NNRat.add (F w κ pts B) (gain w κ pts A u)) (F w κ pts A)) :=
    NNRat.add_le_add (NNRat.add_le_add (NNRat.le_refl _) hgain) (NNRat.le_refl _)
  have hswap : NNRat.eq (NNRat.add (NNRat.add (F w κ pts B) (gain w κ pts A u)) (F w κ pts A))
      (NNRat.add (F w κ pts B) (NNRat.add (F w κ pts A) (gain w κ pts A u))) :=
    NNRat.eq_trans (NNRat.add_assoc_eq _ _ _)
      (NNRat.add_eq_add (NNRat.eq_refl _) (NNRat.add_comm_eq _ _))
  have h3 : NNRat.le (NNRat.add (F w κ pts B) (NNRat.add (F w κ pts A) (gain w κ pts A u)))
      (NNRat.add (F w κ pts B) (F w κ pts (u :: A))) :=
    NNRat.add_le_add (NNRat.le_refl _) (NNRat.le_of_eq (NNRat.eq_symm hA))
  exact NNRat.le_trans h1 (NNRat.le_trans h2 (NNRat.le_trans (NNRat.le_of_eq hswap) h3))

/-! ### Part 4: Exact Finite-k Greedy Bound (`1 - (1 - 1/k)^k`) (T3c) -/

def sumGains {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts S : List (Fin n)) : List (Fin n) → NNRat
  | [] => NNRat.zero
  | u :: us => NNRat.add (gain w κ pts S u) (sumGains w κ pts S us)

theorem missProb_cons_le {n : Nat} (κ : Fin n → Fin n → UnitRat)
    (a : Fin n) (S : List (Fin n)) (x : Fin n) :
    UnitRat.le (missProb κ (a :: S) x) (missProb κ S x) :=
  UnitRat.mul_le_right (UnitRat.comp (κ x a)) (missProb κ S x)

theorem missProb_append_le_right {n : Nat} (κ : Fin n → Fin n → UnitRat)
    (T S : List (Fin n)) (x : Fin n) :
    UnitRat.le (missProb κ (T ++ S) x) (missProb κ S x) := by
  induction T with
  | nil => exact UnitRat.le_refl _
  | cons a rest ih =>
    exact NNRat.le_trans (a := NNRat.ofUnit (missProb κ (a :: (rest ++ S)) x))
      (b := NNRat.ofUnit (missProb κ (rest ++ S) x))
      (c := NNRat.ofUnit (missProb κ S x))
      (missProb_cons_le κ a (rest ++ S) x) ih

theorem gain_append_le_right {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts T S : List (Fin n)) (u : Fin n) :
    NNRat.le (gain w κ pts (T ++ S) u) (gain w κ pts S u) := by
  induction pts with
  | nil => exact NNRat.le_refl _
  | cons x xs ih =>
    unfold gain
    have hm : NNRat.le (NNRat.ofUnit (missProb κ (T ++ S) x)) (NNRat.ofUnit (missProb κ S x)) :=
      missProb_append_le_right κ T S x
    exact NNRat.add_le_add
      (NNRat.mul_le_mul (NNRat.le_refl _) (NNRat.mul_le_mul hm (NNRat.le_refl _))) ih

theorem F_append_le_add_sumGains {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts S T : List (Fin n)) :
    NNRat.le (F w κ pts (T ++ S)) (NNRat.add (F w κ pts S) (sumGains w κ pts S T)) := by
  induction T with
  | nil =>
    unfold sumGains
    exact NNRat.le_of_eq (NNRat.eq_symm (NNRat.add_zero_eq (F w κ pts S)))
  | cons u rest ih =>
    unfold sumGains
    have hstep := F_cons_eq_add_gain w κ pts (rest ++ S) u
    have hg := gain_append_le_right w κ pts rest S u
    have h1 := NNRat.le_trans (NNRat.le_of_eq hstep) (NNRat.add_le_add ih hg)
    have hreassoc : NNRat.eq
        (NNRat.add (NNRat.add (F w κ pts S) (sumGains w κ pts S rest)) (gain w κ pts S u))
        (NNRat.add (F w κ pts S) (NNRat.add (gain w κ pts S u) (sumGains w κ pts S rest))) :=
      NNRat.eq_trans (NNRat.add_assoc_eq _ _ _)
        (NNRat.add_eq_add (NNRat.eq_refl _) (NNRat.add_comm_eq _ _))
    exact NNRat.le_trans h1 (NNRat.le_of_eq hreassoc)

theorem sumGains_le_length_mul {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts S T : List (Fin n)) (gMax : NNRat)
    (hmax : ∀ u : Fin n, u ∈ T → NNRat.le (gain w κ pts S u) gMax) :
    NNRat.le (sumGains w κ pts S T) (NNRat.mul (NNRat.ofNat T.length) gMax) := by
  induction T with
  | nil =>
    unfold sumGains
    exact NNRat.le_of_eq (NNRat.eq_symm (NNRat.ofNat_zero_mul_eq gMax))
  | cons u rest ih =>
    unfold sumGains
    have hu : NNRat.le (gain w κ pts S u) gMax := hmax u (List.Mem.head _)
    have hrest := ih (fun v hv => hmax v (List.Mem.tail _ hv))
    have hsum := NNRat.add_le_add hu hrest
    have hlen : (u :: rest).length = 1 + rest.length := by
      rw [List.length_cons, Nat.add_comm]
    rw [hlen]
    have hdist := NNRat.ofNat_add_mul_eq 1 rest.length gMax
    have h1 : NNRat.eq
        (NNRat.add (NNRat.mul (NNRat.ofNat 1) gMax) (NNRat.mul (NNRat.ofNat rest.length) gMax))
        (NNRat.add gMax (NNRat.mul (NNRat.ofNat rest.length) gMax)) :=
      NNRat.add_eq_add (NNRat.ofNat_one_mul_eq gMax)
        (NNRat.eq_refl (NNRat.mul (NNRat.ofNat rest.length) gMax))
    exact NNRat.le_trans hsum (NNRat.le_of_eq (NNRat.eq_trans (NNRat.eq_symm h1) (NNRat.eq_symm hdist)))

theorem greedy_step_recurrence {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts S Sstar : List (Fin n)) (u : Fin n) (k : Nat)
    (hk_pos : 0 < k) (hSstar_len : Sstar.length = k) (hSstar_nodup : Sstar.Nodup)
    (hu_max : ∀ v : Fin n, v ∈ Sstar → NNRat.le (gain w κ pts S v) (gain w κ pts S u)) :
    NNRat.le
      (NNRat.add (NNRat.mul (NNRat.ofNat (k - 1)) (F w κ pts S)) (F w κ pts Sstar))
      (NNRat.mul (NNRat.ofNat k) (F w κ pts (u :: S))) := by
  have hmono : NNRat.le (F w κ pts Sstar) (F w κ pts (Sstar ++ S)) :=
    F_monotone w κ pts Sstar (Sstar ++ S) hSstar_nodup (fun c hc => List.mem_append_left S hc)
  have htele := F_append_le_add_sumGains w κ pts S Sstar
  have hsum := sumGains_le_length_mul w κ pts S Sstar (gain w κ pts S u) hu_max
  rw [hSstar_len] at hsum
  have hgap : NNRat.le (F w κ pts Sstar)
      (NNRat.add (F w κ pts S) (NNRat.mul (NNRat.ofNat k) (gain w κ pts S u))) :=
    NNRat.le_trans hmono (NNRat.le_trans htele (NNRat.add_le_add (NNRat.le_refl _) hsum))
  have hadd := NNRat.add_le_add (NNRat.le_refl (NNRat.mul (NNRat.ofNat (k - 1)) (F w κ pts S))) hgap
  have hk_split : k - 1 + 1 = k := Nat.sub_add_cancel hk_pos
  have hlhs_combine : NNRat.eq
      (NNRat.add (NNRat.mul (NNRat.ofNat (k - 1)) (F w κ pts S))
        (NNRat.add (F w κ pts S) (NNRat.mul (NNRat.ofNat k) (gain w κ pts S u))))
      (NNRat.add (NNRat.mul (NNRat.ofNat k) (F w κ pts S))
        (NNRat.mul (NNRat.ofNat k) (gain w κ pts S u))) := by
    have a1 := NNRat.eq_symm (NNRat.add_assoc_eq (NNRat.mul (NNRat.ofNat (k - 1)) (F w κ pts S))
      (F w κ pts S) (NNRat.mul (NNRat.ofNat k) (gain w κ pts S u)))
    have a2 : NNRat.eq
        (NNRat.add (NNRat.mul (NNRat.ofNat (k - 1)) (F w κ pts S)) (F w κ pts S))
        (NNRat.mul (NNRat.ofNat k) (F w κ pts S)) := by
      have o1 : NNRat.eq
          (NNRat.add (NNRat.mul (NNRat.ofNat (k - 1)) (F w κ pts S)) (F w κ pts S))
          (NNRat.add (NNRat.mul (NNRat.ofNat (k - 1)) (F w κ pts S)) (NNRat.mul (NNRat.ofNat 1) (F w κ pts S))) :=
        NNRat.add_eq_add (NNRat.eq_refl (NNRat.mul (NNRat.ofNat (k - 1)) (F w κ pts S)))
          (NNRat.eq_symm (NNRat.ofNat_one_mul_eq (F w κ pts S)))
      have o2 := NNRat.eq_symm (NNRat.ofNat_add_mul_eq (k - 1) 1 (F w κ pts S))
      rw [hk_split] at o2
      exact NNRat.eq_trans o1 o2
    exact NNRat.eq_trans a1 (NNRat.add_eq_add a2 (NNRat.eq_refl _))
  have hrhs_combine : NNRat.eq
      (NNRat.add (NNRat.mul (NNRat.ofNat k) (F w κ pts S))
        (NNRat.mul (NNRat.ofNat k) (gain w κ pts S u)))
      (NNRat.mul (NNRat.ofNat k) (F w κ pts (u :: S))) :=
    NNRat.eq_trans
      (NNRat.eq_symm (NNRat.mul_add_left_eq (NNRat.ofNat k) (F w κ pts S) (gain w κ pts S u)))
      (NNRat.mul_eq_mul (NNRat.eq_refl _) (NNRat.eq_symm (F_cons_eq_add_gain w κ pts S u)))
  exact NNRat.le_trans hadd (NNRat.le_of_eq (NNRat.eq_trans hlhs_combine hrhs_combine))

/-- Executable greedy argmax maximizing exact rational `gain` over a nonempty pool `p0 :: ps`. -/
def argmaxGainAux {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts S : List (Fin n)) (best : Fin n) : List (Fin n) → Fin n
  | [] => best
  | y :: ys =>
    match Nat.decLt
        ((gain w κ pts S best).num * (gain w κ pts S y).den)
        ((gain w κ pts S y).num * (gain w κ pts S best).den) with
    | isTrue _ => argmaxGainAux w κ pts S y ys
    | isFalse _ => argmaxGainAux w κ pts S best ys

theorem argmaxGainAux_ge {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts S : List (Fin n)) (best : Fin n) (ys : List (Fin n)) :
    NNRat.le (gain w κ pts S best) (gain w κ pts S (argmaxGainAux w κ pts S best ys)) ∧
    ∀ z : Fin n, z ∈ ys →
      NNRat.le (gain w κ pts S z) (gain w κ pts S (argmaxGainAux w κ pts S best ys)) := by
  induction ys generalizing best with
  | nil => exact ⟨NNRat.le_refl _, fun _ hz => by cases hz⟩
  | cons y ys ih =>
    unfold argmaxGainAux
    cases Nat.decLt
        ((gain w κ pts S best).num * (gain w κ pts S y).den)
        ((gain w κ pts S y).num * (gain w κ pts S best).den) with
    | isTrue hlt =>
      rcases ih y with ⟨hy, hys⟩
      refine ⟨NNRat.le_trans (Nat.le_of_lt hlt) hy, ?_⟩
      intro z hz
      rcases List.mem_cons.mp hz with rfl | hz'
      · exact hy
      · exact hys z hz'
    | isFalse hge =>
      rcases ih best with ⟨hb, hys⟩
      refine ⟨hb, ?_⟩
      intro z hz
      rcases List.mem_cons.mp hz with rfl | hz'
      · exact NNRat.le_trans (Nat.le_of_not_lt hge) hb
      · exact hys z hz'

/-- Executable greedy `Q-Cover` selector running `t` steps over candidate pool `p0 :: ps`. -/
def greedySelect {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts : List (Fin n)) (p0 : Fin n) (ps : List (Fin n)) : Nat → List (Fin n)
  | 0 => []
  | t + 1 =>
    let S := greedySelect w κ pts p0 ps t
    let u := argmaxGainAux w κ pts S p0 ps
    u :: S

/-- Pure `Nat` identity for the greedy induction step (0 `omega` / 0 `Classical.choice`). -/
theorem greedy_coeff_step (k t : Nat) (hk : 0 < k) :
    (k - 1) * (k ^ t - (k - 1) ^ t) + k ^ t = k ^ (t + 1) - (k - 1) ^ (t + 1) := by
  have hle : (k - 1) ^ t ≤ k ^ t := Nat.pow_le_pow_left (Nat.sub_le k 1) t
  have h1 : (k - 1) * (k ^ t - (k - 1) ^ t) = (k - 1) * k ^ t - (k - 1) * (k - 1) ^ t :=
    Nat.mul_sub_left_distrib (k - 1) (k ^ t) ((k - 1) ^ t)
  have h2 : (k - 1) * (k - 1) ^ t = (k - 1) ^ (t + 1) := by
    rw [Nat.pow_succ, Nat.mul_comm]
  have h3 : (k - 1) * k ^ t + k ^ t = k ^ (t + 1) := by
    have hk1 : (k - 1) + 1 = k := Nat.sub_add_cancel hk
    calc (k - 1) * k ^ t + k ^ t
        = (k - 1) * k ^ t + 1 * k ^ t := by rw [Nat.one_mul]
      _ = ((k - 1) + 1) * k ^ t := (Nat.add_mul (k - 1) 1 (k ^ t)).symm
      _ = k * k ^ t := by rw [hk1]
      _ = k ^ (t + 1) := by rw [Nat.pow_succ, Nat.mul_comm]
  have h4 : (k - 1) ^ (t + 1) ≤ (k - 1) * k ^ t := by
    rw [← h2]
    exact Nat.mul_le_mul_left (k - 1) hle
  rw [h1, h2, ← Nat.sub_add_comm h4, h3]

theorem greedy_inductive_bound {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts : List (Fin n)) (p0 : Fin n) (ps : List (Fin n))
    (Sstar : List (Fin n)) (k : Nat)
    (hk_pos : 0 < k) (hSstar_len : Sstar.length = k) (hSstar_nodup : Sstar.Nodup)
    (hSstar_sub : ∀ v : Fin n, v ∈ Sstar → v ∈ p0 :: ps) :
    ∀ t : Nat,
      NNRat.le
        (NNRat.mul (NNRat.ofNat (k ^ t - (k - 1) ^ t)) (F w κ pts Sstar))
        (NNRat.mul (NNRat.ofNat (k ^ t)) (F w κ pts (greedySelect w κ pts p0 ps t))) := by
  intro t
  induction t with
  | zero =>
    simp only [Nat.pow_zero, Nat.sub_self]
    exact NNRat.le_trans (NNRat.le_of_eq (NNRat.ofNat_zero_mul_eq _)) (NNRat.zero_le _)
  | succ t ih =>
    let S := greedySelect w κ pts p0 ps t
    let u := argmaxGainAux w κ pts S p0 ps
    have hu_max : ∀ v : Fin n, v ∈ Sstar → NNRat.le (gain w κ pts S v) (gain w κ pts S u) := by
      intro v hv
      rcases argmaxGainAux_ge w κ pts S p0 ps with ⟨hp0, hps⟩
      rcases List.mem_cons.mp (hSstar_sub v hv) with rfl | hv'
      · exact hp0
      · exact hps v hv'
    have hstep := greedy_step_recurrence w κ pts S Sstar u k hk_pos hSstar_len hSstar_nodup hu_max
    have hmul_ih := NNRat.mul_le_mul (NNRat.le_refl (NNRat.ofNat (k - 1))) ih
    have hmul_step := NNRat.mul_le_mul (NNRat.le_refl (NNRat.ofNat (k ^ t))) hstep
    have hL1 : NNRat.eq
        (NNRat.mul (NNRat.ofNat (k ^ (t + 1) - (k - 1) ^ (t + 1))) (F w κ pts Sstar))
        (NNRat.add
          (NNRat.mul (NNRat.ofNat (k - 1)) (NNRat.mul (NNRat.ofNat (k ^ t - (k - 1) ^ t)) (F w κ pts Sstar)))
          (NNRat.mul (NNRat.ofNat (k ^ t)) (F w κ pts Sstar))) := by
      rw [← greedy_coeff_step k t hk_pos]
      exact NNRat.eq_trans
        (NNRat.ofNat_add_mul_eq ((k - 1) * (k ^ t - (k - 1) ^ t)) (k ^ t) (F w κ pts Sstar))
        (NNRat.add_eq_add (NNRat.eq_symm (NNRat.ofNat_mul_assoc_eq (k - 1) (k ^ t - (k - 1) ^ t) _))
          (NNRat.eq_refl _))
    have hM1 : NNRat.le
        (NNRat.add
          (NNRat.mul (NNRat.ofNat (k - 1)) (NNRat.mul (NNRat.ofNat (k ^ t - (k - 1) ^ t)) (F w κ pts Sstar)))
          (NNRat.mul (NNRat.ofNat (k ^ t)) (F w κ pts Sstar)))
        (NNRat.add
          (NNRat.mul (NNRat.ofNat (k - 1)) (NNRat.mul (NNRat.ofNat (k ^ t)) (F w κ pts S)))
          (NNRat.mul (NNRat.ofNat (k ^ t)) (F w κ pts Sstar))) :=
      NNRat.add_le_add hmul_ih (NNRat.le_refl _)
    have hcomm_mul : NNRat.eq
        (NNRat.mul (NNRat.ofNat (k - 1)) (NNRat.mul (NNRat.ofNat (k ^ t)) (F w κ pts S)))
        (NNRat.mul (NNRat.ofNat (k ^ t)) (NNRat.mul (NNRat.ofNat (k - 1)) (F w κ pts S))) := by
      have a := NNRat.ofNat_mul_assoc_eq (k - 1) (k ^ t) (F w κ pts S)
      have b := NNRat.ofNat_mul_assoc_eq (k ^ t) (k - 1) (F w κ pts S)
      rw [Nat.mul_comm (k ^ t) (k - 1)] at b
      exact NNRat.eq_trans a (NNRat.eq_symm b)
    have hM2 : NNRat.eq
        (NNRat.add
          (NNRat.mul (NNRat.ofNat (k - 1)) (NNRat.mul (NNRat.ofNat (k ^ t)) (F w κ pts S)))
          (NNRat.mul (NNRat.ofNat (k ^ t)) (F w κ pts Sstar)))
        (NNRat.mul (NNRat.ofNat (k ^ t))
          (NNRat.add (NNRat.mul (NNRat.ofNat (k - 1)) (F w κ pts S)) (F w κ pts Sstar))) :=
      NNRat.eq_trans (NNRat.add_eq_add hcomm_mul (NNRat.eq_refl _))
        (NNRat.eq_symm (NNRat.mul_add_left_eq (NNRat.ofNat (k ^ t)) _ _))
    have hR1 : NNRat.eq
        (NNRat.mul (NNRat.ofNat (k ^ t)) (NNRat.mul (NNRat.ofNat k) (F w κ pts (u :: S))))
        (NNRat.mul (NNRat.ofNat (k ^ (t + 1))) (F w κ pts (u :: S))) := by
      have eq1 := NNRat.ofNat_mul_assoc_eq (k ^ t) k (F w κ pts (u :: S))
      rw [← Nat.pow_succ] at eq1
      exact eq1
    exact NNRat.le_trans (NNRat.le_of_eq hL1)
      (NNRat.le_trans hM1
        (NNRat.le_trans (NNRat.le_of_eq hM2)
          (NNRat.le_trans hmul_step (NNRat.le_of_eq hR1))))

/-- **Theorem T3c (Exact Finite-k Greedy Bound: `F(S_k) ≥ (1 - (1 - 1/k)^k) * F(S*)`).** -/
theorem greedy_finite_k_bound {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts : List (Fin n)) (p0 : Fin n) (ps : List (Fin n))
    (Sstar : List (Fin n)) (k : Nat)
    (hk_pos : 0 < k) (hSstar_len : Sstar.length = k) (hSstar_nodup : Sstar.Nodup)
    (hSstar_sub : ∀ v : Fin n, v ∈ Sstar → v ∈ p0 :: ps) :
    NNRat.le
      (NNRat.mul (NNRat.ofNat (k ^ k - (k - 1) ^ k)) (F w κ pts Sstar))
      (NNRat.mul (NNRat.ofNat (k ^ k)) (F w κ pts (greedySelect w κ pts p0 ps k))) :=
  greedy_inductive_bound w κ pts p0 ps Sstar k hk_pos hSstar_len hSstar_nodup hSstar_sub k

/-! ### Part 5: Universal Euler Bound `(1 - (1 - 1/k)^k) ≥ 1 - 1/e` in Pure `Nat` (T3d) -/

/-- Exact `Nat` Bernoulli upward inequality: `(a + 1)^m ≥ a^m + m * a^(m - 1)` for `m ≥ 1`. -/
theorem bernoulli_up : ∀ (a m : Nat), 0 < m →
    a ^ m + m * a ^ (m - 1) ≤ (a + 1) ^ m
  | _, 0, hm => False.elim (Nat.lt_irrefl 0 hm)
  | a, 1, _ => by
    rw [Nat.pow_one, Nat.pow_one, Nat.sub_self, Nat.pow_zero, Nat.mul_one]
    exact Nat.le_refl (a + 1)
  | a, m + 2, _ => by
    have ih := bernoulli_up a (m + 1) (Nat.zero_lt_succ m)
    have hmul := Nat.mul_le_mul_right (a + 1) ih
    have hrhs : (a + 1) ^ (m + 1) * (a + 1) = (a + 1) ^ (m + 2) := (Nat.pow_succ (a + 1) (m + 1)).symm
    rw [hrhs] at hmul
    have hstep : a ^ (m + 2) + (m + 2) * a ^ (m + 1) ≤
        (a ^ (m + 1) + (m + 1) * a ^ m) * (a + 1) := by
      have hexp : (a ^ (m + 1) + (m + 1) * a ^ m) * (a + 1) =
          (a ^ (m + 2) + (m + 2) * a ^ (m + 1)) + (m + 1) * a ^ m := by
        calc (a ^ (m + 1) + (m + 1) * a ^ m) * (a + 1)
            = (a ^ (m + 1) + (m + 1) * a ^ m) * a + (a ^ (m + 1) + (m + 1) * a ^ m) * 1 := Nat.mul_add _ _ _
          _ = (a ^ (m + 1) * a + (m + 1) * a ^ m * a) + (a ^ (m + 1) + (m + 1) * a ^ m) := by
              rw [Nat.add_mul, Nat.mul_one]
          _ = (a ^ (m + 2) + (m + 1) * a ^ (m + 1)) + (a ^ (m + 1) + (m + 1) * a ^ m) := by
              rw [← Nat.pow_succ, Nat.mul_assoc, ← Nat.pow_succ]
          _ = a ^ (m + 2) + ((m + 1) * a ^ (m + 1) + a ^ (m + 1)) + (m + 1) * a ^ m := by
              rw [Nat.add_assoc, ← Nat.add_assoc ((m + 1) * a ^ (m + 1)) _ _, ← Nat.add_assoc]
          _ = (a ^ (m + 2) + (m + 2) * a ^ (m + 1)) + (m + 1) * a ^ m := by
              have hcoef : (m + 1) * a ^ (m + 1) + a ^ (m + 1) = (m + 2) * a ^ (m + 1) := by
                calc (m + 1) * a ^ (m + 1) + a ^ (m + 1)
                    = (m + 1) * a ^ (m + 1) + 1 * a ^ (m + 1) := by rw [Nat.one_mul]
                  _ = (m + 1 + 1) * a ^ (m + 1) := (Nat.add_mul _ _ _).symm
                  _ = (m + 2) * a ^ (m + 1) := rfl
              rw [hcoef]
      rw [hexp]
      exact Nat.le_add_right _ _
    exact Nat.le_trans hstep hmul

/-- Exact `Nat` Bernoulli downward inequality: `(M - 1)^r * M ≥ M^r * (M - r)` for `r ≤ M`. -/
theorem bernoulli_down (M : Nat) : ∀ (r : Nat), r ≤ M →
    M ^ r * (M - r) ≤ (M - 1) ^ r * M
  | 0, _ => by
    rw [Nat.pow_zero, Nat.pow_zero, Nat.sub_zero, Nat.one_mul]
    exact Nat.le_refl M
  | r + 1, hle => by
    have hr : r ≤ M := Nat.le_trans (Nat.le_succ r) hle
    have ih := bernoulli_down M r hr
    have h1 : 1 ≤ M := Nat.le_trans (Nat.succ_le_succ (Nat.zero_le r)) hle
    have hmul := Nat.mul_le_mul_left (M - 1) ih
    have hrhs : (M - 1) * ((M - 1) ^ r * M) = (M - 1) ^ (r + 1) * M := by
      rw [← Nat.mul_assoc, Nat.mul_comm (M - 1) ((M - 1) ^ r), ← Nat.pow_succ]
    rw [hrhs] at hmul
    have hquad : M * (M - (r + 1)) ≤ (M - 1) * (M - r) := by
      have hpos : 0 < M - r := Nat.sub_pos_of_lt (Nat.lt_of_succ_le hle)
      have eqA : M - r = (M - (r + 1)) + 1 := by
        rw [Nat.sub_add_eq, Nat.sub_add_cancel hpos]
      have eqB : M = (M - 1) + 1 := (Nat.sub_add_cancel h1).symm
      have h1_le : M - (r + 1) ≤ M - 1 := Nat.sub_le_sub_left (Nat.succ_le_succ (Nat.zero_le r)) M
      calc M * (M - (r + 1))
          = ((M - 1) + 1) * (M - (r + 1)) := by rw [← eqB]
        _ = (M - 1) * (M - (r + 1)) + (M - (r + 1)) := by rw [Nat.add_mul, Nat.one_mul]
        _ ≤ (M - 1) * (M - (r + 1)) + (M - 1) := Nat.add_le_add_left h1_le _
        _ = (M - 1) * ((M - (r + 1)) + 1) := by rw [Nat.mul_add, Nat.mul_one]
        _ = (M - 1) * (M - r) := by rw [← eqA]
    have hstep : M ^ (r + 1) * (M - (r + 1)) ≤ (M - 1) * (M ^ r * (M - r)) := by
      calc M ^ (r + 1) * (M - (r + 1))
          = M ^ r * (M * (M - (r + 1))) := by rw [Nat.pow_succ, Nat.mul_assoc]
        _ ≤ M ^ r * ((M - 1) * (M - r)) := Nat.mul_le_mul_left (M ^ r) hquad
        _ = (M - 1) * (M ^ r * (M - r)) := by rw [Nat.mul_left_comm]
    exact Nat.le_trans hstep hmul

/-- Sequence `a_m = (1 + 1/m)^m` is monotone increasing:
    `(m + 1)^(2m + 1) ≤ m^m * (m + 2)^(m + 1)`. -/
theorem euler_lower_step (m : Nat) (_hm : 0 < m) :
    (m + 1) ^ (2 * m + 1) ≤ m ^ m * (m + 2) ^ (m + 1) := by
  let M := (m + 1) * (m + 1)
  have hM_exp : M = m * m + m + m + 1 := by
    calc (m + 1) * (m + 1)
        = m * (m + 1) + 1 * (m + 1) := Nat.add_mul m 1 (m + 1)
      _ = (m * m + m * 1) + (m + 1) := by rw [Nat.mul_add, Nat.one_mul]
      _ = m * m + m + m + 1 := by rw [Nat.mul_one, ← Nat.add_assoc]
  have hm_le_M : m ≤ M := by
    rw [hM_exp]
    exact Nat.le_trans (Nat.le_add_left m (m * m)) (Nat.le_trans (Nat.le_add_right _ m) (Nat.le_add_right _ 1))
  have hM_pos : 0 < M := Nat.mul_pos (Nat.zero_lt_succ m) (Nat.zero_lt_succ m)
  have hM_sub1 : M - 1 = m * (m + 2) := by
    have hsq : M = m * (m + 2) + 1 := by
      rw [hM_exp, Nat.mul_add]
      have h2m : m * 2 = m + m := Nat.mul_two m
      rw [h2m, ← Nat.add_assoc]
    rw [hsq, Nat.add_sub_cancel]
  have hbern := bernoulli_down M m hm_le_M
  have h1 := Nat.mul_le_mul_right (m + 2) hbern
  have hcubic : (m + 1) * M ≤ (M - m) * (m + 2) := by
    have hMm : M - m = m * m + m + 1 := by
      have hre : M = (m * m + m + 1) + m := by
        rw [hM_exp, Nat.add_right_comm (m * m + m) m 1]
      rw [hre, Nat.add_sub_cancel]
    have hMm_eq : (m + 1) * M + 1 = (M - m) * (m + 2) := by
      rw [hMm, hM_exp]
      have hA : (m + 1) * (m * m + m + m + 1) =
          m * (m * m) + (m * m + m * m + m * m) + (m + m + m) + 1 := by
        calc (m + 1) * (m * m + m + m + 1)
            = m * (m * m + m + m + 1) + (m * m + m + m + 1) := by rw [Nat.add_mul, Nat.one_mul]
          _ = (m * (m * m) + m * m + m * m + m) + (m * m + m + m + 1) := by
              rw [Nat.mul_add, Nat.mul_add, Nat.mul_add, Nat.mul_one]
          _ = m * (m * m) + (m * m + m * m + m * m) + (m + m + m) + 1 := by
              simp only [Nat.add_assoc]
              rw [Nat.add_left_comm m (m * m) (m + (m + 1))]
      have hB : (m * m + m + 1) * (m + 2) =
          m * (m * m) + (m * m + m * m + m * m) + (m + m + m) + 2 := by
        calc (m * m + m + 1) * (m + 2)
            = (m * m + m + 1) * m + (m * m + m + 1) * 2 := Nat.mul_add _ m 2
          _ = (m * m * m + m * m + 1 * m) + ((m * m + m + 1) + (m * m + m + 1)) := by
              rw [Nat.add_mul, Nat.add_mul, Nat.mul_two]
          _ = m * (m * m) + (m * m + m * m + m * m) + (m + m + m) + 2 := by
              rw [Nat.one_mul, Nat.mul_comm (m * m) m]
              have h11 : 1 + 1 = 2 := rfl
              rw [← h11]
              simp only [Nat.add_assoc]
              rw [Nat.add_left_comm m (m * m) (m + (1 + (m * m + (m + 1))))]
              rw [Nat.add_left_comm 1 (m * m) (m + 1)]
              rw [Nat.add_left_comm m (m * m) (1 + (m + 1))]
              rw [Nat.add_left_comm m (m * m) (m + (1 + (m + 1)))]
              rw [Nat.add_left_comm 1 m 1]
      rw [hA, hB]
    rw [← hMm_eq]
    exact Nat.le_succ _
  have hpowM : M ^ m = (m + 1) ^ (2 * m) := by
    have h2 : (m + 1) ^ 2 = M := by
      show (m + 1) ^ 2 = (m + 1) * (m + 1)
      rw [Nat.pow_succ, Nat.pow_one]
    rw [← h2, ← Nat.pow_mul]
  have hpowM1 : (M - 1) ^ m = m ^ m * (m + 2) ^ m := by
    rw [hM_sub1, Nat.mul_pow]
  have hL_eq : (m + 1) ^ (2 * m + 1) * M = M ^ m * ((m + 1) * M) := by
    rw [Nat.pow_succ, hpowM, Nat.mul_assoc]
  have hR_eq : (M - 1) ^ m * M * (m + 2) = m ^ m * (m + 2) ^ (m + 1) * M := by
    rw [hpowM1, Nat.pow_succ (m + 2) m]
    calc m ^ m * (m + 2) ^ m * M * (m + 2)
        = m ^ m * (m + 2) ^ m * (M * (m + 2)) := Nat.mul_assoc _ _ _
      _ = m ^ m * (m + 2) ^ m * ((m + 2) * M) := by rw [Nat.mul_comm M (m + 2)]
      _ = m ^ m * ((m + 2) ^ m * (m + 2)) * M := by
          rw [Nat.mul_assoc (m ^ m) ((m + 2) ^ m) _, ← Nat.mul_assoc ((m + 2) ^ m) (m + 2) M,
              ← Nat.mul_assoc (m ^ m) _ M]
  have hchain : (m + 1) ^ (2 * m + 1) * M ≤ m ^ m * (m + 2) ^ (m + 1) * M := by
    rw [hL_eq, ← hR_eq]
    have hmid : M ^ m * ((m + 1) * M) ≤ M ^ m * (M - m) * (m + 2) := by
      rw [Nat.mul_assoc (M ^ m) (M - m) (m + 2)]
      exact Nat.mul_le_mul_left (M ^ m) hcubic
    exact Nat.le_trans hmid h1
  exact Nat.le_of_mul_le_mul_right hchain hM_pos

/-- Monotonicity of `a_m = (m + 1)^m / m^m`: if `0 < m ≤ N`, then `a_m ≤ a_N`. -/
theorem euler_lower_mono (m N : Nat) (hm : 0 < m) (hle : m ≤ N) :
    (m + 1) ^ m * N ^ N ≤ (N + 1) ^ N * m ^ m := by
  induction N with
  | zero => exact False.elim (Nat.not_lt_zero _ (Nat.lt_of_lt_of_le hm hle))
  | succ N ih =>
    cases Nat.decEq m (N + 1) with
    | isTrue heq =>
      rw [heq]; exact Nat.le_refl _
    | isFalse hne =>
      have hmN : m ≤ N := Nat.le_of_lt_succ (Nat.lt_of_le_of_ne hle hne)
      have hNpos : 0 < N := Nat.lt_of_lt_of_le hm hmN
      have h1 := ih hmN
      have h2 := euler_lower_step N hNpos
      let am : NNRat := ⟨(m + 1) ^ m, m ^ m, Nat.pow_pos hm⟩
      let aN : NNRat := ⟨(N + 1) ^ N, N ^ N, Nat.pow_pos hNpos⟩
      let aN1 : NNRat := ⟨(N + 2) ^ (N + 1), (N + 1) ^ (N + 1), Nat.pow_pos (Nat.zero_lt_succ N)⟩
      have h1_le : NNRat.le am aN := h1
      have hstep_le : NNRat.le aN aN1 := by
        unfold NNRat.le aN aN1; dsimp only
        have hpow : (N + 1) ^ N * (N + 1) ^ (N + 1) = (N + 1) ^ (2 * N + 1) := by
          rw [← Nat.pow_add]
          congr 1
          rw [Nat.two_mul, ← Nat.add_assoc]
        rw [hpow, Nat.mul_comm ((N + 2) ^ (N + 1)) (N ^ N)]
        exact h2
      exact NNRat.le_trans h1_le hstep_le

/-- Sequence `c_k = ((k - 1)/k)^k` is monotone increasing for `k ≥ 1`:
    `(k - 1)^k * (k + 1)^(k + 1) ≤ k^(k + 1) * k^k`. -/
theorem greedy_err_step (k : Nat) (hk : 0 < k) :
    (k - 1) ^ k * (k + 1) ^ (k + 1) ≤ k ^ (k + 1) * k ^ k := by
  let a := k * k - 1
  have hk2 : 1 ≤ k * k := Nat.mul_pos hk hk
  have ha1 : a + 1 = k * k := Nat.sub_add_cancel hk2
  have hdiff : (k - 1) * (k + 1) = a := by
    have hk1 : k = (k - 1) + 1 := (Nat.sub_add_cancel hk).symm
    have hmul : (k - 1) * (k + 1) + 1 = k * k := by
      have hkp1 : k + 1 = (k - 1) + 2 := by
        calc k + 1 = ((k - 1) + 1) + 1 := by rw [← hk1]
          _ = (k - 1) + 2 := Nat.add_assoc (k - 1) 1 1
      rw [hkp1]
      calc (k - 1) * ((k - 1) + 2) + 1
          = (k - 1) * (k - 1) + ((k - 1) + (k - 1)) + 1 := by rw [Nat.mul_add, Nat.mul_two]
        _ = ((k - 1) + 1) * ((k - 1) + 1) := by
            rw [Nat.add_mul, Nat.mul_add, Nat.one_mul, Nat.mul_one]
            simp only [Nat.add_assoc]
        _ = k * k := by rw [← hk1]
    show (k - 1) * (k + 1) = k * k - 1
    rw [← hmul, Nat.add_sub_cancel]
  have hbern := bernoulli_up a k hk
  have hmul := Nat.mul_le_mul_left k hbern
  have hrhs : k * (a + 1) ^ k = k ^ (k + 1) * k ^ k := by
    rw [ha1, Nat.mul_pow k k k, ← Nat.mul_assoc, Nat.mul_comm k (k ^ k), ← Nat.pow_succ]
  rw [hrhs] at hmul
  have hstep : (k + 1) * a ^ k ≤ k * (a ^ k + k * a ^ (k - 1)) := by
    rw [Nat.mul_add, ← Nat.mul_assoc k k (a ^ (k - 1))]
    have hpow_a : a * a ^ (k - 1) = a ^ k := by
      have hk1 : k - 1 + 1 = k := Nat.sub_add_cancel hk
      calc a * a ^ (k - 1) = a ^ (k - 1) * a := Nat.mul_comm _ _
        _ = a ^ (k - 1 + 1) := (Nat.pow_succ a (k - 1)).symm
        _ = a ^ k := by rw [hk1]
    have hkk : k * k * a ^ (k - 1) = a ^ k + a ^ (k - 1) := by
      rw [← ha1, Nat.add_mul, Nat.one_mul, hpow_a]
    rw [hkk]
    have hkp1 : (k + 1) * a ^ k = k * a ^ k + a ^ k := by rw [Nat.add_mul, Nat.one_mul]
    rw [hkp1, ← Nat.add_assoc]
    exact Nat.le_add_right _ _
  have hlhs : (k - 1) ^ k * (k + 1) ^ (k + 1) = (k + 1) * a ^ k := by
    rw [Nat.pow_succ (k + 1) k, ← Nat.mul_assoc, ← Nat.mul_pow, hdiff, Nat.mul_comm]
  rw [hlhs]
  exact Nat.le_trans hstep hmul

/-- Monotonicity of `c_k = ((k - 1)/k)^k`: if `0 < k ≤ N`, then `c_k ≤ c_N`. -/
theorem greedy_err_mono (k N : Nat) (hk : 0 < k) (hle : k ≤ N) :
    (k - 1) ^ k * N ^ N ≤ (N - 1) ^ N * k ^ k := by
  induction N with
  | zero => exact False.elim (Nat.not_lt_zero _ (Nat.lt_of_lt_of_le hk hle))
  | succ N ih =>
    cases Nat.decEq k (N + 1) with
    | isTrue heq => rw [heq]; exact Nat.le_refl _
    | isFalse hne =>
      have hkN : k ≤ N := Nat.le_of_lt_succ (Nat.lt_of_le_of_ne hle hne)
      have hNpos : 0 < N := Nat.lt_of_lt_of_le hk hkN
      have h1 := ih hkN
      have h2 := greedy_err_step N hNpos
      let ck : NNRat := ⟨(k - 1) ^ k, k ^ k, Nat.pow_pos hk⟩
      let cN : NNRat := ⟨(N - 1) ^ N, N ^ N, Nat.pow_pos hNpos⟩
      let cN1 : NNRat := ⟨N ^ (N + 1), (N + 1) ^ (N + 1), Nat.pow_pos (Nat.zero_lt_succ N)⟩
      have h1_le : NNRat.le ck cN := h1
      have hstep : NNRat.le cN cN1 := h2
      exact NNRat.le_trans h1_le hstep

/-- **Universal Euler Sandwich (`T3d-1`)**: For EVERY `k ≥ 1` and EVERY `m ≥ 1`,
    `(k - 1)^k * (m + 1)^m ≤ m^m * k^k`, i.e., `(1 - 1/k)^k ≤ 1 / (1 + 1/m)^m`
    (whose infimum over `m → ∞` is literally `1 / e`). -/
theorem euler_sandwich (k m : Nat) (hk : 0 < k) (hm : 0 < m) :
    (k - 1) ^ k * (m + 1) ^ m ≤ m ^ m * k ^ k := by
  let N := max k (m + 1)
  have hkN : k ≤ N := Nat.le_max_left k (m + 1)
  have hm1N : m + 1 ≤ N := Nat.le_max_right k (m + 1)
  have hNpos : 0 < N := Nat.lt_of_lt_of_le hk hkN
  have hmN1 : m ≤ N - 1 := Nat.le_sub_one_of_lt hm1N
  have hck := greedy_err_mono k N hk hkN
  have ham : (m + 1) ^ m * (N - 1) ^ (N - 1) ≤ N ^ (N - 1) * m ^ m := by
    have h := euler_lower_mono m (N - 1) hm hmN1
    have hcancel : N - 1 + 1 = N := Nat.sub_add_cancel hNpos
    rw [hcancel] at h
    exact h
  have hbridge : (N - 1) ^ N * N ^ (N - 1) ≤ (N - 1) ^ (N - 1) * N ^ N := by
    have hN1 : N - 1 + 1 = N := Nat.sub_add_cancel hNpos
    have hpowL : (N - 1) ^ N = (N - 1) ^ (N - 1) * (N - 1) := by
      calc (N - 1) ^ N = (N - 1) ^ (N - 1 + 1) := by rw [hN1]
        _ = (N - 1) ^ (N - 1) * (N - 1) := Nat.pow_succ (N - 1) (N - 1)
    have hpowR : N ^ N = N ^ (N - 1) * N := by
      calc N ^ N = N ^ (N - 1 + 1) := by rw [hN1]
        _ = N ^ (N - 1) * N := Nat.pow_succ N (N - 1)
    rw [hpowL, hpowR]
    have hL : (N - 1) ^ (N - 1) * (N - 1) * N ^ (N - 1) =
        (N - 1) * ((N - 1) ^ (N - 1) * N ^ (N - 1)) := by
      rw [Nat.mul_comm ((N - 1) ^ (N - 1)) (N - 1), Nat.mul_assoc]
    have hR : (N - 1) ^ (N - 1) * (N ^ (N - 1) * N) =
        N * ((N - 1) ^ (N - 1) * N ^ (N - 1)) := by
      rw [Nat.mul_comm (N ^ (N - 1)) N, Nat.mul_left_comm]
    rw [hL, hR]
    exact Nat.mul_le_mul_right _ (Nat.sub_le N 1)
  let ck : NNRat := ⟨(k - 1) ^ k, k ^ k, Nat.pow_pos hk⟩
  let cN : NNRat := ⟨(N - 1) ^ N, N ^ N, Nat.pow_pos hNpos⟩
  let invAN1 : NNRat := ⟨(N - 1) ^ (N - 1), N ^ (N - 1), Nat.pow_pos hNpos⟩
  let invAm : NNRat := ⟨m ^ m, (m + 1) ^ m, Nat.pow_pos (Nat.zero_lt_succ m)⟩
  have h1 : NNRat.le ck cN := hck
  have h2 : NNRat.le cN invAN1 := hbridge
  have h3 : NNRat.le invAN1 invAm := by
    unfold NNRat.le invAN1 invAm; dsimp only
    rw [Nat.mul_comm ((N - 1) ^ (N - 1)) ((m + 1) ^ m)]
    rw [Nat.mul_comm (m ^ m) (N ^ (N - 1))]
    exact ham
  exact NNRat.le_trans h1 (NNRat.le_trans h2 h3)

/-- **Theorem T3d (Universal `1 - 1/e` Greedy Approximation Lower Bound).**
    For EVERY budget `k ≥ 1` and EVERY Euler approximant `m ≥ 1`, executable `greedySelect`
    satisfies `F(S_k) ≥ (1 - 1 / (1 + 1/m)^m) * F(S*)`, whose supremum over `m` is `1 - 1/e`. -/
theorem greedy_universal_euler_bound {n : Nat} (w : Fin n → NNRat) (κ : Fin n → Fin n → UnitRat)
    (pts : List (Fin n)) (p0 : Fin n) (ps : List (Fin n))
    (Sstar : List (Fin n)) (k m : Nat)
    (hk_pos : 0 < k) (hm_pos : 0 < m)
    (hSstar_len : Sstar.length = k) (hSstar_nodup : Sstar.Nodup)
    (hSstar_sub : ∀ v : Fin n, v ∈ Sstar → v ∈ p0 :: ps) :
    NNRat.le
      (NNRat.mul (NNRat.ofNat ((m + 1) ^ m - m ^ m)) (F w κ pts Sstar))
      (NNRat.mul (NNRat.ofNat ((m + 1) ^ m)) (F w κ pts (greedySelect w κ pts p0 ps k))) := by
  have hfin := greedy_finite_k_bound w κ pts p0 ps Sstar k hk_pos hSstar_len hSstar_nodup hSstar_sub
  have heul := euler_sandwich k m hk_pos hm_pos
  have hratio : ((m + 1) ^ m - m ^ m) * k ^ k ≤ (k ^ k - (k - 1) ^ k) * (m + 1) ^ m := by
    rw [Nat.sub_mul, Nat.sub_mul, Nat.mul_comm ((m + 1) ^ m) (k ^ k)]
    exact Nat.sub_le_sub_left heul (k ^ k * (m + 1) ^ m)
  let coeff1 : NNRat := ⟨(m + 1) ^ m - m ^ m, (m + 1) ^ m, Nat.pow_pos (Nat.zero_lt_succ m)⟩
  let coeff2 : NNRat := ⟨k ^ k - (k - 1) ^ k, k ^ k, Nat.pow_pos hk_pos⟩
  have hc_le : NNRat.le coeff1 coeff2 := by
    unfold NNRat.le coeff1 coeff2; dsimp only
    exact hratio
  have hstep1 : NNRat.le (NNRat.mul coeff1 (F w κ pts Sstar)) (NNRat.mul coeff2 (F w κ pts Sstar)) :=
    NNRat.mul_le_mul hc_le (NNRat.le_refl _)
  let fStar := F w κ pts Sstar
  let fGrd := F w κ pts (greedySelect w κ pts p0 ps k)
  have hstep2 : NNRat.le (NNRat.mul coeff2 fStar) fGrd := by
    show (k ^ k - (k - 1) ^ k) * fStar.num * fGrd.den ≤ fGrd.num * (k ^ k * fStar.den)
    have hfin' : (k ^ k - (k - 1) ^ k) * fStar.num * fGrd.den ≤ k ^ k * fGrd.num * fStar.den := by
      simpa [NNRat.le, NNRat.mul, NNRat.ofNat, fStar, fGrd] using hfin
    have hR : fGrd.num * (k ^ k * fStar.den) = k ^ k * fGrd.num * fStar.den := by
      rw [Nat.mul_left_comm, ← Nat.mul_assoc]
    rw [hR]
    exact hfin'
  have hcomb : NNRat.le (NNRat.mul coeff1 fStar) fGrd := NNRat.le_trans hstep1 hstep2
  have hcomb' : ((m + 1) ^ m - m ^ m) * fStar.num * fGrd.den ≤ fGrd.num * ((m + 1) ^ m * fStar.den) :=
    hcomb
  show ((m + 1) ^ m - m ^ m) * fStar.num * (1 * fGrd.den) ≤
    (m + 1) ^ m * fGrd.num * (1 * fStar.den)
  simp only [Nat.one_mul]
  have hR2 : fGrd.num * ((m + 1) ^ m * fStar.den) = (m + 1) ^ m * fGrd.num * fStar.den := by
    rw [Nat.mul_left_comm, ← Nat.mul_assoc]
  rw [← hR2]
  exact hcomb'

/-! ### Axiom Audit -/
#print axioms F_cons_eq_add_gain
#print axioms F_monotone
#print axioms submodular_gain_antitone
#print axioms submodular_crossing
#print axioms greedy_finite_k_bound
#print axioms euler_sandwich
#print axioms greedy_universal_euler_bound

end CoverTTC.SubmodularQCover
