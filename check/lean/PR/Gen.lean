import PR.Prog

/-! # Glue for the generated files: checks decided once by the kernel, and putting the chunks of a tree together -/

/-! Lists of numbers written directly as literals: `z![3, -5]` is the list of integers `[3, -5]`, `n![3, 5]` the list of
natural numbers `[3, 5]`, `nat% 7` the natural number `7`. This only saves Lean the search for a number type at each entry. -/

declare_syntax_cat zlit
syntax num : zlit
syntax "-" num : zlit
syntax "z![" zlit,* "]" : term
syntax "n![" num,* "]" : term
syntax "nat% " num : term

open Lean Elab Term Meta in
elab_rules : term
  | `(z![ $xs,* ]) => do
    let es ← xs.getElems.mapM fun x => match x with
      | `(zlit| $n:num) => pure (mkApp (mkConst ``Int.ofNat) (mkRawNatLit n.getNat))
      | `(zlit| - $n:num) => pure (if n.getNat = 0 then mkApp (mkConst ``Int.ofNat) (mkRawNatLit 0) else mkApp (mkConst ``Int.negSucc) (mkRawNatLit (n.getNat - 1)))
      | _ => throwUnsupportedSyntax
    mkListLit (mkConst ``Int) es.toList
  | `(n![ $xs,* ]) => mkListLit (mkConst ``Nat) (xs.getElems.toList.map fun n => mkRawNatLit n.getNat)
  | `(nat% $n:num) => pure (mkRawNatLit n.getNat)

/-! `tree% "..."` writes a tree of boxes as text, root first: a capital letter is a cut along axis A = 0, B = 1, ...,
followed by its two halves; a small letter is a leaf whose slab is measured along axis a = 0, b = 1, ... -/

syntax "tree% " str : term

open Lean Elab Term Meta in
/-- reads one tree from the front of the text -/
partial def readTree (s : ByteArray) (i : Nat) : Option (Expr × Nat) := do
  let c ← s[i]?
  if 97 ≤ c.toNat then return (mkApp (mkConst ``PR.Tr.leaf) (mkRawNatLit (c.toNat - 97)), i + 1)
  let (l, j) ← readTree s (i + 1)
  let (r, k) ← readTree s j
  return (mkApp3 (mkConst ``PR.Tr.node) (mkRawNatLit (c.toNat - 65)) l r, k)

open Lean Elab Term Meta in
elab_rules : term
  | `(tree% $s:str) => do
    let b := s.getString.toUTF8
    match readTree b 0 with
    | some (e, k) => if k = b.size then return e else throwError "tree%: text left over"
    | none => throwError "tree%: text ends too early"

namespace PR

instance (Off S S' M : ℕ) (P : PLayer) (nin : ℕ) (row : List ℤ) (b : ℤ) (c : ℕ) : Decidable (RowOK Off S S' M P nin row b c) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _ ∧ _ ∧ _))

def rowsB (Off S S' M : ℕ) (P : PLayer) (nin : ℕ) : List (List ℤ) → List ℤ → List ℕ → Bool
  | row :: W, b :: bs, c :: cs => decide (RowOK Off S S' M P nin row b c) && rowsB Off S S' M P nin W bs cs
  | [], [], [] => true
  | _, _, _ => false

theorem rowsB_ok {Off S S' M nin : ℕ} {P : PLayer} : ∀ {W : List (List ℤ)} {b : List ℤ} {C : List ℕ}, rowsB Off S S' M P nin W b C = true → RowsOK Off S S' M P nin W b C
  | row :: W, b :: bs, c :: cs, h => by
      simp only [rowsB, Bool.and_eq_true, decide_eq_true_eq] at h; exact ⟨h.1, rowsB_ok h.2⟩
  | [], [], [], _ => trivial
  | [], [], _ :: _, h => by simp [rowsB] at h
  | [], _ :: _, _, h => by simp [rowsB] at h
  | _ :: _, [], _, h => by simp [rowsB] at h
  | _ :: _, _ :: _, [], h => by simp [rowsB] at h

def netB (H n Off Z : ℕ) : ℕ → ℕ → ℕ → List Layer → List PLayer → Bool
  | S, M, nin, L :: Ls, P :: Ps =>
      (decide (nin < 2 ^ 22) && (decide (P.M < H) && (decide (P.cols = packCols Z nin (L.W.map (shiftRow P.Hw))) &&
        (decide (P.acols = packCols Z nin (L.W.map fun r => r.map Int.natAbs)) && rowsB Off S (S * 2 ^ L.s) M P nin L.W L.b P.C)))) &&
      (decide (2 * P.M + n + 2 < H) && (Nat.beq P.kn (2 * L.W.length + 2) && netB H n Off Z (S * 2 ^ L.s) (2 * P.M + n + 2) L.W.length Ls Ps))
  | _, _, _, [], [] => true
  | _, _, _, _, _ => false

theorem netB_ok {H n Off Z : ℕ} : ∀ {S M nin : ℕ} {N : List Layer} {Ps : List PLayer}, netB H n Off Z S M nin N Ps = true → NetOK H n Off Z S M nin N Ps
  | S, M, nin, L :: Ls, P :: Ps, h => by
      simp only [netB, Bool.and_eq_true, decide_eq_true_eq, Nat.beq_eq] at h
      exact ⟨⟨h.1.1, h.1.2.1, h.1.2.2.1, h.1.2.2.2.1, rowsB_ok h.1.2.2.2.2⟩, h.2.1, h.2.2.1, netB_ok h.2.2.2⟩
  | _, _, _, [], [], _ => trivial
  | _, _, _, [], _ :: _, h => by simp [netB] at h
  | _, _, _, _ :: _, [], h => by simp [netB] at h

noncomputable def setupB (P : Setup) (N : List Layer) : Bool :=
  Nat.beq P.Off (off P.X P.H (P.d + 1)) && (Nat.ble 1 P.S0 && (Nat.ble (P.Min + P.r0 + 1) P.H && (decide (P.pows = (List.range P.d).map (fun j => P.X ^ (j + 1))) &&
    (decide (N.length ≠ 0) && (Nat.beq P.Sout (outScale P.S0 N) && (Nat.ble (P.S0 * 2 ^ 23 + (2 * P.d + 2) * (P.Min * 2 ^ 23 + P.S0)) (P.r0 * 2 ^ 46) && netB P.H (P.d + 1) P.Off P.Z P.S0 (P.Min + P.r0) P.d N P.layers))))))

theorem setupB_ok {P : Setup} {N : List Layer} (h : setupB P N = true) : SetupOK P N := by
  simp only [setupB, Bool.and_eq_true, decide_eq_true_eq, Nat.beq_eq, Nat.ble_eq] at h
  exact ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, fun h0 => h.2.2.2.2.1 (by rw [h0]; rfl), h.2.2.2.2.2.1, h.2.2.2.2.2.2.1, netB_ok h.2.2.2.2.2.2.2⟩

/-- the two halves of a box, as data -/
noncomputable def halves (i : ℕ) (b : IBox) : Option (IBox × IBox) := splitK none i b fun x y => some (x, y)

theorem halves_spec {i : ℕ} {b bl br : IBox} (h : halves i b = some (bl, br)) {α : Type} (bot : α) (k : IBox → IBox → α) : splitK bot i b k = k bl br := by
  unfold halves splitK at h; unfold splitK
  simp only at h ⊢
  cases hc : (Nat.beq (Nat.mul 2 (Nat.div (b.getD i (0, 0)).2 2)) (b.getD i (0, 0)).2 && (Nat.ble (Nat.div (b.getD i (0, 0)).2 2) (b.getD i (0, 0)).1 && Nat.ble (Nat.succ i) b.length)) with
  | false => rw [hc] at h; exact absurd h (by simp)
  | true => rw [hc] at h; simp only [Option.some.injEq, Prod.mk.injEq] at h; rw [h.1, h.2]

theorem treeN_node {P : Setup} {i T Nl Nr : ℕ} {l r : Tr} {b bl br : IBox} (h : halves i b = some (bl, br)) (hl : treeN P l T bl ≤ Nl) (hr : treeN P r T br ≤ Nr) :
    treeN P (Tr.node i l r) (T + 1) b ≤ Nl + Nr := by
  show splitK (Nat.mul 1048576 (Nat.pow 2 (Nat.succ T))) i b (fun bl br => Nat.add (treeN P l T bl) (treeN P r T br)) ≤ _
  rw [halves_spec h]; exact Nat.add_le_add hl hr

theorem near_refl {d : ℕ} (x : Fin d → ℝ) : Near x x := fun i => by rw [sub_self, abs_zero]; positivity

open MeasureTheory in
/-- `agree_volume` with the count bounded by a number first. (Multiplying the count itself would make the kernel evaluate the
whole tree a second time only to compare types.) -/
theorem agree_volume_le {P : Setup} {N : List Layer} (ok : SetupOK P N) {p : Pr ℕ} {m : ℕ} (hc : P.claim = p.labels P.d m) (hv : p.varsL ≤ P.d) (hl : p.maxLabel < m)
    (hm : ∀ hN : N ≠ [], (N.getLast hN).W.length = m) {t : Tr} {T K D B : ℕ} (hD : 0 < D) (h : treeN P t T (box1 P.H P.S0 P.d) ≤ B) (hB : Nat.ble (D * B) (K * 2 ^ (20 + T)) = true) :
    volume {x | x ∈ unitBox P.d ∧ ¬ ∀ x' y, Near x' x → MNet N (List.ofFn x') y → Picks y (p.run (List.ofFn x'))} ≤ ENNReal.ofReal (K / D) * volume (unitBox P.d) :=
  agree_volume ok hc hv hl hm hD ((Nat.mul_le_mul_left D h).trans (by rwa [Nat.ble_eq] at hB))

/-- from every machine evaluation to the network as a function on real numbers -/
theorem volume_exact {d : ℕ} {N : List Layer} (hN : ∀ L ∈ N, L.W.length = L.b.length) {p : (Fin d → ℝ) → ℕ} {r : ENNReal}
    (h : MeasureTheory.volume {x : Fin d → ℝ | x ∈ unitBox d ∧ ¬ ∀ x' y, Near x' x → MNet N (List.ofFn x') y → Picks y (p x')} ≤ r) :
    MeasureTheory.volume {x : Fin d → ℝ | x ∈ unitBox d ∧ ¬ Picks (netR N (List.ofFn x)) (p x)} ≤ r := by
  refine (MeasureTheory.measure_mono ?_).trans h
  rintro x ⟨hx, hb⟩
  exact ⟨hx, fun g => hb (g x _ (near_refl x) (MNet.exact N _ hN))⟩

theorem le_of_ble {a b : ℕ} (h : Nat.ble a b = true) : a ≤ b := by rwa [Nat.ble_eq] at h

/-! ## finite domains -/

/-- the list of `g` zeros with a one at place `a` -/
def oneHot (g a : ℕ) : List ℕ := (List.range g).map fun i => if i = a then 1 else 0

theorem oneHot_le (g a : ℕ) : ∀ t ∈ oneHot g a, t ≤ 1 := by
  simp only [oneHot, List.mem_map]; rintro _ ⟨i, _, rfl⟩; split_ifs <;> omega

theorem oneHot_length (g a : ℕ) : (oneHot g a).length = g := by simp [oneHot]

/-- everything about a network on a finite domain, decided once by the kernel -/
noncomputable def finB (H Z S0 r0 Sout nin : ℕ) (layers : List PLayer) (N : List Layer) : Bool :=
  (Nat.ble (S0 + 1) H && (Nat.ble 1 S0 && Nat.ble ((2 * nin + 2) * S0) (r0 * 2 ^ 23))) && (decide (N.length ≠ 0) && (Nat.beq Sout (outScale S0 N) && netB H 1 H Z S0 S0 nin N layers))

theorem point_sound {H Z S0 r0 Sout nin : ℕ} {layers : List PLayer} {N : List Layer} (h0 : finB H Z S0 r0 Sout nin layers N = true) {c : Cl} {x : List ℕ}
    (hx : ∀ t ∈ x, t ≤ 1) (hl : x.length = nin) (h : pointB H Z S0 r0 Sout layers c x = true) {y : List ℝ} (hy : MNet N (x.map fun t : ℕ => (t : ℝ)) y) : c.holds y := by
  simp only [finB, Bool.and_eq_true, decide_eq_true_eq, Nat.beq_eq, Nat.ble_eq] at h0
  exact pointB_sound (by omega) h0.1.2.1 h0.1.2.2 (fun h => h0.2.1 (by rw [h]; rfl)) h0.2.2.1 (netB_ok h0.2.2.2) hx hl h hy

/-- a guarded check that says yes: guard and check both say yes -/
theorem bif_and {c p : Bool} (h : bif' c p false = true) : c = true ∧ p = true := by
  cases c with
  | false => exact absurd h (by simp)
  | true => exact ⟨rfl, h⟩

theorem map_toNat_ofNat {l : List ℤ} (h : (l.all fun v => decide (0 ≤ v)) = true) : (l.map Int.toNat).map Int.ofNat = l := by
  rw [List.map_map]; conv_rhs => rw [← List.map_id l]
  apply List.map_congr_left; intro v hv
  exact Int.toNat_of_nonneg (of_decide_eq_true (List.all_eq_true.1 h v hv))

theorem getD_ofFn {d : ℕ} (x : Fin d → ℝ) (i : ℕ) (h : i < d) : (List.ofFn x).getD i 0 = x ⟨i, h⟩ := by
  simp [List.getD_eq_getElem?_getD, h]

theorem treeB_node {P : Setup} {i : ℕ} {l r : Tr} {b bl br : IBox} (h : halves i b = some (bl, br)) (hl : treeB P l bl = true) (hr : treeB P r br = true) :
    treeB P (Tr.node i l r) b = true := by
  show splitK false i b (fun bl br => bif' (treeB P l bl) (treeB P r br) false) = _
  rw [halves_spec h, hl, hr]

end PR
