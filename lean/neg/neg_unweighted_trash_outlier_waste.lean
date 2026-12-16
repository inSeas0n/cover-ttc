/-
  Negative Control 2: Unweighted Gonzalez without support gate gets baited by q=0 trash outliers (T2).
  Expected: MUST FAIL elaboration (rc = 1) under `lean -D warningAsError=true -D warn.sorry=true`.
-/

namespace CoverTTC.Neg.UnweightedTrashWaste

def antiTrashDist (x y : Fin 4) : Nat :=
  match x.val, y.val with
  | 0, 0 => 0 | 1, 1 => 0 | 2, 2 => 0 | 3, 3 => 0
  | 0, 1 => 1 | 1, 0 => 1
  | 0, 2 => 4 | 2, 0 => 4
  | 1, 2 => 4 | 2, 1 => 4
  | _, 3 => 100 | 3, _ => 100
  | _, _ => 0

def antiTrashQ (x : Fin 4) : Nat :=
  match x.val with
  | 0 => 90
  | 1 => 85
  | 2 => 60
  | _ => 0

def distToSet (c0 : Fin 4) : List (Fin 4) → Fin 4 → Nat
  | [], x => antiTrashDist x c0
  | c :: cs, x => min (antiTrashDist x c) (distToSet c0 cs x)

def argmaxDistAux (c0 : Fin 4) (cs : List (Fin 4)) (best : Fin 4) : List (Fin 4) → Fin 4
  | [] => best
  | y :: ys =>
    match Nat.decLt (distToSet c0 cs best) (distToSet c0 cs y) with
    | isTrue _ => argmaxDistAux c0 cs y ys
    | isFalse _ => argmaxDistAux c0 cs best ys

def gonzalezExtra (p0 : Fin 4) (ps : List (Fin 4)) (c0 : Fin 4) : Nat → List (Fin 4)
  | 0 => []
  | s + 1 =>
    let prev := gonzalezExtra p0 ps c0 s
    argmaxDistAux c0 prev p0 ps :: prev

def trashCount (tau : Nat) : List (Fin 4) → Nat
  | [] => 0
  | c :: cs =>
    (match Nat.decLt (antiTrashQ c) tau with | isTrue _ => 1 | isFalse _ => 0) + trashCount tau cs

/-- FALSE CLAIM (must fail elaboration): claiming unweighted Gonzalez (`k = 2`) has 0 trash picks
    on the anti-trash space (in fact it picks the `q = 0` outlier `3`, so `trashCount = 1 ≠ 0`). -/
theorem neg_unweighted_zero_trash :
    let p0 : Fin 4 := ⟨0, by decide⟩
    let unw := gonzalezExtra p0 [⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩] p0 1
    trashCount 50 (p0 :: unw) = 0 := by
  decide

end CoverTTC.Neg.UnweightedTrashWaste
