/-
  Negative Control 5: Basin radius strictly smaller than covering radius breaks deterministic hit (T1b).
  Expected: MUST FAIL elaboration (rc = 1) under `lean -D warningAsError=true -D warn.sorry=true`.
-/

namespace CoverTTC.Neg.BasinSmallerThanCoveringRadius

def line3Dist (x y : Fin 3) : Nat :=
  match Nat.decLe x.val y.val with
  | isTrue _ => y.val - x.val
  | isFalse _ => x.val - y.val

def distToSet (c0 : Fin 3) : List (Fin 3) → Fin 3 → Nat
  | [], x => line3Dist x c0
  | c :: cs, x => min (line3Dist x c) (distToSet c0 cs x)

/-- FALSE CLAIM (must fail elaboration): with selected center set `S = [0]` (covering radius `2`)
    and target basin `zStar = 2` with radius `r0 = 1 < 2`, claiming `∃ c ∈ S, d(c, zStar) ≤ 1`
    is FALSE (`d(0, 2) = 2 > 1`). -/
theorem neg_basin_hit_when_r0_lt_rho :
    let c0 : Fin 3 := ⟨0, by decide⟩
    let zStar : Fin 3 := ⟨2, by decide⟩
    let r0 : Nat := 1
    distToSet c0 [] zStar ≤ r0 := by
  decide

end CoverTTC.Neg.BasinSmallerThanCoveringRadius
