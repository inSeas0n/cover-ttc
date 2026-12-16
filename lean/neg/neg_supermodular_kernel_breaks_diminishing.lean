/-
  Negative Control 3: Supermodular synergistic kernel breaks diminishing marginal returns (T3).
  Expected: MUST FAIL elaboration (rc = 1) under `lean -D warningAsError=true -D warn.sorry=true`.
-/

namespace CoverTTC.Neg.SupermodularBreaksDiminishing

/-- Synergistic (supermodular) objective `F_super(S) = |S|^2`, where adding an element
    to a larger set yields a LARGER marginal gain than adding to a smaller set. -/
def FSuper (S : List (Fin 3)) : Nat :=
  S.length * S.length

def gainSuper (S : List (Fin 3)) (u : Fin 3) : Nat :=
  FSuper (u :: S) - FSuper S

/-- FALSE CLAIM (must fail elaboration): diminishing returns `gainSuper B u ≤ gainSuper A u`
    for `A = [] ⊆ B = [0]` and `u = 1` (`gainSuper [0] 1 = 3 ≤ 1 = gainSuper [] 1` is FALSE). -/
theorem neg_supermodular_diminishing_returns :
    let A : List (Fin 3) := []
    let B : List (Fin 3) := [⟨0, by decide⟩]
    let u : Fin 3 := ⟨1, by decide⟩
    gainSuper B u ≤ gainSuper A u := by
  decide

end CoverTTC.Neg.SupermodularBreaksDiminishing
