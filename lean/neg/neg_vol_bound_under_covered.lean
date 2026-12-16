/-
  Negative Control 6: Volume bound under-covered (`N * sigma(rho) < 1`) cannot cover sphere (T4a).
  Expected: MUST FAIL elaboration (rc = 1) under `lean -D warningAsError=true -D warn.sorry=true`.
-/

namespace CoverTTC.Neg.VolBoundUnderCovered

def cap (i : Fin 3) (ω : Fin 4) : Bool :=
  decide (i.val = ω.val)

def unionCap (ω : Fin 4) : Bool :=
  cap ⟨0, by decide⟩ ω || cap ⟨1, by decide⟩ ω || cap ⟨2, by decide⟩ ω

/-- FALSE CLAIM (must fail elaboration): `N = 3` caps of normalized area `1/4` (`N * σ = 3/4 < 1`)
    cannot cover a 4-cell unit sphere (cell `ω = 3` is an uncovered Voronoi hole!). -/
theorem neg_under_covered_sphere :
    ∀ ω : Fin 4, unionCap ω = true := by
  decide

end CoverTTC.Neg.VolBoundUnderCovered
