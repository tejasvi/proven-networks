import PR.Sem
import PR.Val

/-! # One layer: the packed computation encloses every machine value -/

namespace PR

variable {X H : ℕ}

/-- `p = (a, r)` encloses the number `x` at scale `S`, with room for the rounding `k / 2^23 * |S x|` that it causes in the
next layer; `M` bounds both the digits of `a` and the number itself. -/
def Enc (X H : ℕ) (S : ℝ) (ξ : List ℝ) (M k : ℕ) (p : ℕ × ℕ) (x : ℝ) : Prop :=
  |S * x - val X H ξ p.1| + k / 2 ^ 23 * |S * x| ≤ p.2 ∧ |S * x| ≤ M ∧ Small X H M ξ.length p.1

/-- the same without the bound on the number (outputs of a linear layer) -/
def EncO (X H : ℕ) (S : ℝ) (ξ : List ℝ) (M : ℕ) (p : ℕ × ℕ) (x : ℝ) : Prop :=
  |S * x - val X H ξ p.1| ≤ p.2 ∧ Small X H M ξ.length p.1

/-- `Σ a_j w_j` over natural numbers -/
def dotN : List ℕ → List ℕ → ℕ
  | a :: as, w :: ws => a * w + dotN as ws
  | _, _ => 0

/-- columns packed over the rows, first row lowest -/
def packCols (Z nin : ℕ) : List (List ℕ) → List ℕ
  | [] => List.replicate nin 0
  | row :: rows => List.zipWith (fun w c => w + Z * c) row (packCols Z nin rows)

theorem dotA_eq (l : List (ℕ × ℕ)) (m : List ℕ) (acc : ℕ) : dotA l m acc = acc + dotN (l.map Prod.fst) m := by
  induction l generalizing m acc with
  | nil => cases m <;> simp [dotN, dotA]
  | cons p l ih => cases m with
    | nil => simp [dotN, dotA]
    | cons c cs => show dotA l cs (acc + p.1 * c) = _; rw [ih]; simp [dotN]; ring

theorem dotR_eq (l : List (ℕ × ℕ)) (m : List ℕ) (acc : ℕ) : dotR l m acc = acc + dotN (l.map Prod.snd) m := by
  induction l generalizing m acc with
  | nil => cases m <;> simp [dotN, dotR]
  | cons p l ih => cases m with
    | nil => simp [dotN, dotR]
    | cons c cs => show dotR l cs (acc + p.2 * c) = _; rw [ih]; simp [dotN]; ring

theorem sumA_eq (l : List (ℕ × ℕ)) (acc : ℕ) : sumA l acc = acc + (l.map Prod.fst).sum := by
  induction l generalizing acc with
  | nil => simp [sumA]
  | cons p l ih => show sumA l (acc + p.1) = _; rw [ih]; simp; ring

theorem dotN_le (a w : List ℕ) (Wm : ℕ) (h : ∀ v ∈ w, v ≤ Wm) : dotN a w ≤ a.sum * Wm := by
  induction a generalizing w with
  | nil => simp [dotN]
  | cons x a ih => cases w with
    | nil => simp [dotN]
    | cons v w =>
      have := ih w fun u hu => h u (List.mem_cons_of_mem _ hu)
      have hv := Nat.mul_le_mul_left x (h v (by simp))
      simp only [dotN, List.sum_cons]; nlinarith

theorem dotN_zip (Z : ℕ) : ∀ (a row cs : List ℕ), row.length = cs.length →
    dotN a (List.zipWith (fun w c => w + Z * c) row cs) = dotN a row + Z * dotN a cs
  | [], _, _, _ => by simp [dotN]
  | _ :: _, [], [], _ => by simp [dotN]
  | x :: a, w :: row, c :: cs, h => by
      simp only [List.zipWith_cons_cons, dotN]; rw [dotN_zip Z a row cs (by simpa using h)]; ring

theorem packCols_length (Z nin : ℕ) : ∀ (rows : List (List ℕ)), (∀ r ∈ rows, r.length = nin) → (packCols Z nin rows).length = nin
  | [], _ => by simp [packCols]
  | r :: rows, h => by
      simp only [packCols, List.length_zipWith]
      rw [packCols_length Z nin rows fun q hq => h q (List.mem_cons_of_mem _ hq), h r (by simp), min_self]

theorem dotN_replicate (a : List ℕ) (n : ℕ) : dotN a (List.replicate n 0) = 0 := by
  induction a generalizing n with
  | nil => simp [dotN]
  | cons x a ih => cases n <;> simp [dotN, List.replicate, ih]

/-- **Unpacking.** The lowest digit of the packed sum is the first row's sum, the rest belongs to the other rows. -/
theorem unpack (Z nin : ℕ) (a row : List ℕ) (rows : List (List ℕ)) (hr : ∀ r ∈ row :: rows, r.length = nin) (h : dotN a row < Z) :
    dotN a (packCols Z nin (row :: rows)) % Z = dotN a row ∧ dotN a (packCols Z nin (row :: rows)) / Z = dotN a (packCols Z nin rows) := by
  have e : dotN a (packCols Z nin (row :: rows)) = dotN a row + Z * dotN a (packCols Z nin rows) :=
    dotN_zip Z a row _ (by rw [packCols_length Z nin rows fun q hq => hr q (List.mem_cons_of_mem _ hq), hr row (by simp)])
  rw [e]; constructor
  · rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt h]
  · rw [Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt h, zero_add]

/-- What must hold between one row of a layer and the numbers prepared for the engine. `S`, `S'`: scales before and after,
`M`: bound for the inputs. -/
def RowOK (Off S S' M : ℕ) (P : PLayer) (nin : ℕ) (row : List ℤ) (b : ℤ) (c : ℕ) : Prop :=
  row.length = nin ∧ (∀ w ∈ row, 0 ≤ w + (P.Hw : ℤ) ∧ w + (P.Hw : ℤ) ≤ P.Wm ∧ w.natAbs ≤ P.Wm) ∧
  (c : ℤ) = P.K + Off * (1 - row.sum) + b * S ∧
  (row.map Int.natAbs).sum * M + b.natAbs * S ≤ P.M ∧
  (2 * nin + 2) * 2 ^ 77 * (b.natAbs * S) + 4 * nin * S' ≤ P.rho * 2 ^ 100

/-- the weights of a row, shifted to be natural numbers -/
def shiftRow (Hw : ℕ) (row : List ℤ) : List ℕ := row.map fun w : ℤ => (w + Hw).toNat

/-- the terms of one unit -/
def terms (M : ℕ) (row : List ℤ) (l : List (ℕ × ℕ)) : List Term := List.zipWith (fun w p => (w, M, p.1)) row l

theorem terms_sum (Off Hw M : ℕ) : ∀ (row : List ℤ) (l : List (ℕ × ℕ)), row.length = l.length → (∀ w ∈ row, 0 ≤ w + (Hw : ℤ)) →
    ((dotN (l.map Prod.fst) (shiftRow Hw row) : ℕ) : ℤ) =
      ((terms M row l).map fun p => p.1 * ((p.2.2 : ℤ) - Off)).sum + Off * row.sum + Hw * ((l.map Prod.fst).sum : ℕ)
  | [], [], _, _ => by simp [dotN, terms, shiftRow]
  | w :: row, p :: l, h, hw => by
      have ih := terms_sum Off Hw M row l (by simpa using h) fun v hv => hw v (List.mem_cons_of_mem _ hv)
      have h0 := Int.toNat_of_nonneg (hw w (by simp))
      simp only [terms, shiftRow, List.zipWith_cons_cons, List.map_cons, List.sum_cons, dotN] at ih ⊢
      push_cast at ih ⊢; rw [ih, h0]; ring

theorem terms_wsum (M : ℕ) : ∀ (row : List ℤ) (l : List (ℕ × ℕ)), row.length = l.length → wsum (terms M row l) = (row.map Int.natAbs).sum * M
  | [], [], _ => by simp [wsum, terms]
  | w :: row, p :: l, h => by
      have ih := terms_wsum M row l (by simpa using h)
      simp only [wsum, terms, List.zipWith_cons_cons, List.map_cons, List.sum_cons] at ih ⊢; rw [ih]; ring

/-- One unit: the packed form of its digits encloses every machine value. -/
theorem row_sound (hX : X = 2 * H) {S S' s M nin : ℕ} (hS0 : 0 < S) (hS : S' = S * 2 ^ s) {P : PLayer} {ξs : List ℝ} {l : List (ℕ × ℕ)} {x : List ℝ}
    (hl : List.Forall₂ (Enc X H S (1 :: ξs) M (2 * nin + 2)) l x) (hnin : l.length = nin) (hn22 : nin < 2 ^ 22) (hPM : P.M < H)
    {row : List ℤ} {b : ℤ} {c : ℕ} (ok : RowOK (off X H (ξs.length + 1)) S S' M P nin row b c) {y : ℝ} (hy : MUnit s row b x y) :
    EncO X H S' (1 :: ξs) P.M (dotN (l.map Prod.fst) (shiftRow P.Hw row) + c - (P.Hw * (l.map Prod.fst).sum + P.K),
      dotN (l.map Prod.snd) (row.map Int.natAbs) + P.rho) y := by
  obtain ⟨o1, o2, o3, o4, o5⟩ := ok
  set Off := off X H (ξs.length + 1) with hOff
  have hrl : row.length = l.length := by rw [o1, hnin]
  set T := terms M row l
  have hT : ∀ p ∈ T, Small X H p.2.1 (1 :: ξs).length p.2.2 := by
    have : ∀ (row : List ℤ) (l : List (ℕ × ℕ)) (x : List ℝ), List.Forall₂ (Enc X H S (1 :: ξs) M (2 * nin + 2)) l x → ∀ p ∈ terms M row l, Small X H p.2.1 (1 :: ξs).length p.2.2 := by
      intro row l x h; induction h generalizing row with
      | nil => cases row <;> simp [terms]
      | cons hq _ ih => cases row with
        | nil => simp [terms]
        | cons w row =>
          intro p hp; simp only [terms, List.zipWith_cons_cons, List.mem_cons] at hp
          rcases hp with rfl | hp
          · exact hq.2.2
          · exact ih row p hp
    exact this row l x hl
  have hws := terms_wsum M row l hrl
  have hbS : (b * S : ℤ).natAbs = b.natAbs * S := by rw [Int.natAbs_mul, Int.natAbs_natCast]
  have hw : wsum T + (b * S : ℤ).natAbs ≤ P.M := by rw [hws, hbS]; exact o4
  have nn := lin_nonneg hX (ξs.length + 1) T (b * S) (by simp) hT (by omega)
  have ts := terms_sum Off P.Hw M row l hrl fun w hw => (o2 w hw).1
  -- the natural-number subtraction is exact
  have ha : ((dotN (l.map Prod.fst) (shiftRow P.Hw row) + c - (P.Hw * (l.map Prod.fst).sum + P.K) : ℕ) : ℤ) =
      (T.map fun p => p.1 * ((p.2.2 : ℤ) - Off)).sum + b * S + Off := by
    have e : ((dotN (l.map Prod.fst) (shiftRow P.Hw row) + c : ℕ) : ℤ) - ((P.Hw * (l.map Prod.fst).sum + P.K : ℕ) : ℤ) =
        (T.map fun p => p.1 * ((p.2.2 : ℤ) - Off)).sum + b * S + Off := by
      push_cast at ts ⊢; rw [ts, o3]; ring
    rw [Nat.cast_sub, e]
    zify; push_cast at e nn ⊢; linarith
  obtain ⟨hv, hsm⟩ := lin_comb hX (1 :: ξs) T (b * S) _ (by simp) hT (by omega) (by simpa using ha)
  refine ⟨?_, Small.mono hw hsm⟩
  rw [hv]; simp only [List.headD_cons, mul_one]
  -- exact value against the form, together with the rounding caused by the inputs
  have ex : ∀ (row : List ℤ) (l : List (ℕ × ℕ)) (x : List ℝ), List.Forall₂ (Enc X H S (1 :: ξs) M (2 * nin + 2)) l x → row.length = l.length →
      |(S : ℝ) * (2 ^ s * (prods s row x).sum) - ((terms M row l).map fun p => (p.1 : ℝ) * val X H (1 :: ξs) p.2.2).sum| +
        ((2 * nin + 2 : ℕ) : ℝ) / 2 ^ 23 * (S * 2 ^ s * ((prods s row x).map abs).sum) ≤ dotN (l.map Prod.snd) (row.map Int.natAbs) := by
    intro row l x h; induction h generalizing row with
    | nil => intro h; cases row with
      | nil => simp [prods, terms, dotN]
      | cons _ _ => simp at h
    | @cons p t l x hq _ ih => intro h; cases row with
      | nil => simp at h
      | cons w row =>
        have ih := ih row (by simpa using h)
        simp only [prods, terms, List.zipWith_cons_cons, List.sum_cons, List.map_cons, dotN] at ih ⊢
        have h2 : (2 : ℝ) ^ s ≠ 0 := by positivity
        have e : (S : ℝ) * (2 ^ s * ((w : ℝ) / 2 ^ s * t + (List.zipWith (fun (w : ℤ) (t : ℝ) => (w : ℝ) / 2 ^ s * t) row x).sum)) -
            ((w : ℝ) * val X H (1 :: ξs) p.1 + ((List.zipWith (fun (w : ℤ) (p : ℕ × ℕ) => ((w, M, p.1) : Term)) row l).map fun p => (p.1 : ℝ) * val X H (1 :: ξs) p.2.2).sum) =
            (w : ℝ) * (S * t - val X H (1 :: ξs) p.1) + ((S : ℝ) * (2 ^ s * (List.zipWith (fun (w : ℤ) (t : ℝ) => (w : ℝ) / 2 ^ s * t) row x).sum) - ((List.zipWith (fun (w : ℤ) (p : ℕ × ℕ) => ((w, M, p.1) : Term)) row l).map fun p => (p.1 : ℝ) * val X H (1 :: ξs) p.2.2).sum) := by
          field_simp; ring
        have a1 : (S : ℝ) * 2 ^ s * |(w : ℝ) / 2 ^ s * t| = |(w : ℝ)| * |S * t| := by
          rw [abs_mul, abs_div, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 2 ^ s), abs_of_nonneg (by positivity : (0 : ℝ) ≤ S)]; field_simp
        have h1 := mul_le_mul_of_nonneg_left hq.1 (abs_nonneg (w : ℝ))
        have nw : ((w.natAbs : ℕ) : ℝ) = |(w : ℝ)| := by rw [Nat.cast_natAbs, Int.cast_abs]
        rw [e, mul_add, a1]; push_cast at h1 ih ⊢
        have t1 := abs_add_le ((w : ℝ) * (S * t - val X H (1 :: ξs) p.1)) ((S : ℝ) * (2 ^ s * (List.zipWith (fun (w : ℤ) (t : ℝ) => (w : ℝ) / 2 ^ s * t) row x).sum) - ((List.zipWith (fun (w : ℤ) (p : ℕ × ℕ) => ((w, M, p.1) : Term)) row l).map fun p => (p.1 : ℝ) * val X H (1 :: ξs) p.2.2).sum)
        rw [abs_mul] at t1
        nlinarith [t1, h1, ih]
  have e1 := ex row l x hl hrl
  -- rounding
  have hS0' : (0 : ℝ) < S := by exact_mod_cast hS0
  have e2 := hy.error (by rw [hrl]; exact hl.length_eq) (by omega)
  rw [o1] at e2
  have hba : |(b : ℝ)| = (b.natAbs : ℝ) := by rw [Nat.cast_natAbs, Int.cast_abs]
  rw [hba] at e2
  have hS' : (S' : ℝ) = S * 2 ^ s := by rw [hS]; push_cast; ring
  set Q := ((prods s row x).map abs).sum
  have rnd : (S' : ℝ) * |y - unitR s row b x| ≤ P.rho + ((2 * nin + 2 : ℕ) : ℝ) / 2 ^ 23 * (S * 2 ^ s * Q) := by
    have o5' : ((2 * nin + 2) * 2 ^ 77 * (b.natAbs * S) + 4 * nin * S' : ℝ) ≤ P.rho * 2 ^ 100 := by exact_mod_cast o5
    have p2 : (0 : ℝ) < 2 ^ s := by positivity
    calc (S' : ℝ) * |y - unitR s row b x| ≤ S' * ((2 * nin + 2) * ((b.natAbs : ℝ) / 2 ^ s + Q) / 2 ^ 23 + 4 * nin / 2 ^ 100) :=
          mul_le_mul_of_nonneg_left e2 (by positivity)
      _ = ((2 * nin + 2) * 2 ^ 77 * (b.natAbs * S) + 4 * nin * S') / 2 ^ 100 + ((2 * nin + 2 : ℕ) : ℝ) / 2 ^ 23 * (S * 2 ^ s * Q) := by
          rw [hS']; push_cast; field_simp; ring
      _ ≤ P.rho + ((2 * nin + 2 : ℕ) : ℝ) / 2 ^ 23 * (S * 2 ^ s * Q) := by gcongr; rw [div_le_iff₀ (by positivity)]; exact o5'
  have split : (S' : ℝ) * y - (((terms M row l).map fun p => (p.1 : ℝ) * val X H (1 :: ξs) p.2.2).sum + ((b * S : ℤ) : ℝ)) =
      (S * (2 ^ s * (prods s row x).sum) - ((terms M row l).map fun p => (p.1 : ℝ) * val X H (1 :: ξs) p.2.2).sum) + S' * (y - unitR s row b x) := by
    unfold unitR; rw [hS']; push_cast; field_simp; ring
  rw [split]; push_cast
  refine (abs_add_le _ _).trans ?_
  have t2 : |(S' : ℝ) * (y - unitR s row b x)| = S' * |y - unitR s row b x| := by rw [abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ S')]
  rw [t2]; linarith

end PR
