/-
  Negative Control 1: Dropping triangle inequality breaks Gonzalez 2-approximation (T1).
  Expected: MUST FAIL elaboration (rc = 1) under `lean -D warningAsError=true -D warn.sorry=true`.
-/

namespace CoverTTC.Neg.TriangleIneqDropped

/-- Semi-metric space satisfying `d_self` and `d_symm`, but DROPPING `d_tri`. -/
structure FinSemiMetric (n : Nat) where
  d : Fin n → Fin n → Nat
  d_self : ∀ x, d x x = 0
  d_symm : ∀ x y, d x y = d y x

def badDist (x y : Fin 3) : Nat :=
  match x.val, y.val with
  | 0, 0 => 0 | 1, 1 => 0 | 2, 2 => 0
  | 0, 1 => 1 | 1, 0 => 1
  | 1, 2 => 1 | 2, 1 => 1
  | 0, 2 => 10 | 2, 0 => 10
  | _, _ => 0

def badSemiMetric : FinSemiMetric 3 where
  d := badDist
  d_self := by decide
  d_symm := by decide

def distToSet {n : Nat} (M : FinSemiMetric n) (c0 : Fin n) : List (Fin n) → Fin n → Nat
  | [], x => M.d x c0
  | c :: cs, x => min (M.d x c) (distToSet M c0 cs x)

def coveringRadius {n : Nat} (M : FinSemiMetric n) (c0 : Fin n) (cs : List (Fin n)) :
    List (Fin n) → Nat
  | [] => 0
  | x :: xs => max (distToSet M c0 cs x) (coveringRadius M c0 cs xs)

/-- FALSE CLAIM (must fail elaboration): without triangle inequality, Gonzalez (`c0 = 0`, `k = 1`)
    has covering radius 10 while optimal center `o0 = 1` has covering radius 1 (`10 ≤ 2 * 1` is FALSE). -/
theorem neg_gonzalez_two_approx_without_tri :
    let pts : List (Fin 3) := [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩]
    let c0 : Fin 3 := ⟨0, by decide⟩
    let o0 : Fin 3 := ⟨1, by decide⟩
    coveringRadius badSemiMetric c0 [] pts ≤ 2 * coveringRadius badSemiMetric o0 [] pts := by
  decide

end CoverTTC.Neg.TriangleIneqDropped
