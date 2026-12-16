/-
  Negative Control 7: Violated polar-polytope convexity / uncertified facet breaks covering bound (T4b).
  Expected: MUST FAIL elaboration (rc = 1) under `lean -D warningAsError=true -D warn.sorry=true`.
-/

namespace CoverTTC.Neg.PolarConvexityViolated

def dotI : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: us, b :: vs => a * b + dotI us vs

def normSqI (u : List Int) : Int := dotI u u

/-- Non-covering single-hemisphere vertex set `{e0, e1, e2, e3}` on S^3 (`U2 = 1`)
    claiming polar bound `R2_num = 4, R2_den = 1` (`cos² ≥ 1/4`) globally without closing
    the antipodal facets (violating global polar polytope closure / convexity).
    Tested at uncovered antipodal Voronoi-hole ray `x = (-1, -1, -1, -1)`. -/
def openHemisphereVerts : List (List Int) :=
  [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]

def holeRay : List Int := [-1, -1, -1, -1]

/-- FALSE CLAIM (must fail elaboration): claiming there exists a vertex `v ∈ openHemisphereVerts`
    with `0 ≤ ⟨holeRay, v⟩` and `‖holeRay‖² * ‖v‖² ≤ 4 * ⟨holeRay, v⟩²`
    (for every vertex, `⟨holeRay, v⟩ = -1 < 0`!). -/
theorem neg_polar_bound_on_uncovered_ray :
    ∃ v ∈ openHemisphereVerts,
      0 ≤ dotI holeRay v ∧
      normSqI holeRay * normSqI v * 1 ≤ 1 * 4 * (dotI holeRay v * dotI holeRay v) := by
  decide

end CoverTTC.Neg.PolarConvexityViolated
