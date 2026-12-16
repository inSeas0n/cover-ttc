/-
  Negative Control 4: Negative quality weight breaks monotonicity of Q-Cover objective (T3).
  Expected: MUST FAIL elaboration (rc = 1) under `lean -D warningAsError=true -D warn.sorry=true`.
-/

namespace CoverTTC.Neg.NegativeWeightBreaksMonotonicity

/-- Signed integer objective `F_signed(S) = ∑_x w(x) * covered(S, x)` allowing negative `w(x)`. -/
def wSigned (x : Fin 2) : Int :=
  match x.val with
  | 0 => -5
  | _ => 1

def covered (S : List (Fin 2)) (x : Fin 2) : Int :=
  if S.contains x then 1 else 0

def FSigned (pts S : List (Fin 2)) : Int :=
  match pts with
  | [] => 0
  | x :: xs => wSigned x * covered S x + FSigned xs S

/-- FALSE CLAIM (must fail elaboration): claiming monotonicity `F([]) ≤ F([0])` when `w(0) = -5`
    (`0 ≤ -5` is FALSE). -/
theorem neg_negative_weight_monotone :
    let pts : List (Fin 2) := [⟨0, by decide⟩, ⟨1, by decide⟩]
    FSigned pts [] ≤ FSigned pts [⟨0, by decide⟩] := by
  decide

end CoverTTC.Neg.NegativeWeightBreaksMonotonicity
