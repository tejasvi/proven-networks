import PR.Layer

/-! # The whole network: if the engine accepts, its enclosures contain every machine value -/

namespace PR

variable {X H : ℕ}

/-- all rows of a layer satisfy `RowOK` -/
def RowsOK (Off S S' M : ℕ) (P : PLayer) (nin : ℕ) : List (List ℤ) → List ℤ → List ℕ → Prop
  | row :: W, b :: bs, c :: cs => RowOK Off S S' M P nin row b c ∧ RowsOK Off S S' M P nin W bs cs
  | [], [], [] => True
  | _, _, _ => False

/-- The prepared layer `P` belongs to the layer `L`; decided once for each network by the kernel. -/
def LayerOK (H Off Z S M nin : ℕ) (L : Layer) (P : PLayer) : Prop :=
  nin < 2 ^ 22 ∧ P.M < H ∧ P.cols = packCols Z nin (L.W.map (shiftRow P.Hw)) ∧ P.acols = packCols Z nin (L.W.map fun r => r.map Int.natAbs) ∧
    RowsOK Off S (S * 2 ^ L.s) M P nin L.W L.b P.C

theorem natAbs_row_le {P : PLayer} {row : List ℤ} (h : ∀ w ∈ row, 0 ≤ w + (P.Hw : ℤ) ∧ w + (P.Hw : ℤ) ≤ P.Wm ∧ w.natAbs ≤ P.Wm) :
    (∀ v ∈ shiftRow P.Hw row, v ≤ P.Wm) ∧ (∀ v ∈ row.map Int.natAbs, v ≤ P.Wm) := by
  constructor
  · simp only [shiftRow, List.mem_map]; rintro _ ⟨w, hw, rfl⟩; have := h w hw; omega
  · simp only [List.mem_map]; rintro _ ⟨w, hw, rfl⟩; exact (h w hw).2.2

theorem rowsOK_length {Off S S' M nin : ℕ} {P : PLayer} : ∀ {W : List (List ℤ)} {b : List ℤ} {C : List ℕ}, RowsOK Off S S' M P nin W b C → ∀ r ∈ W, r.length = nin
  | [], [], [], _ => by simp
  | row :: W, _ :: _, _ :: _, h => by
      intro r hr; rcases List.mem_cons.1 hr with rfl | hr
      · exact h.1.1
      · exact rowsOK_length h.2 r hr

theorem outs_sound (hX : X = 2 * H) {S S' s M nin Z : ℕ} (hS0 : 0 < S) (hS : S' = S * 2 ^ s) {P : PLayer} {ξs : List ℝ} {l : List (ℕ × ℕ)} {x : List ℝ}
    (hl : List.Forall₂ (Enc X H S (1 :: ξs) M (2 * nin + 2)) l x) (hnin : l.length = nin) (hn22 : nin < 2 ^ 22) (hPM : P.M < H)
    (hA : (l.map Prod.fst).sum * P.Wm < Z) (hR : (l.map Prod.snd).sum * P.Wm < Z) :
    ∀ (W : List (List ℤ)) (b : List ℤ) (C : List ℕ) (ys : List ℝ), RowsOK (off X H (ξs.length + 1)) S S' M P nin W b C → MRows s x W b ys →
      List.Forall₂ (EncO X H S' (1 :: ξs) P.M)
        (outs Z (P.Hw * (l.map Prod.fst).sum + P.K) P.rho C (dotN (l.map Prod.fst) (packCols Z nin (W.map (shiftRow P.Hw)))) (dotN (l.map Prod.snd) (packCols Z nin (W.map fun r => r.map Int.natAbs)))) ys
  | [], [], [], [], _, _ => List.Forall₂.nil
  | row :: W, b :: bs, c :: cs, y :: ys, ok, hy => by
      have hlen := rowsOK_length ok
      obtain ⟨b1, b2⟩ := natAbs_row_le ok.1.2.1
      have u1 := unpack Z nin (l.map Prod.fst) (shiftRow P.Hw row) (W.map (shiftRow P.Hw)) (by
        simp only [List.mem_cons, List.mem_map]; rintro r (rfl | ⟨q, hq, rfl⟩)
        · simp [shiftRow, hlen row (by simp)]
        · simp [shiftRow, hlen q (by simp [hq])]) ((dotN_le _ _ _ b1).trans_lt hA)
      have u2 := unpack Z nin (l.map Prod.snd) (row.map Int.natAbs) (W.map fun r => r.map Int.natAbs) (by
        simp only [List.mem_cons, List.mem_map]; rintro r (rfl | ⟨q, hq, rfl⟩)
        · simp [hlen row (by simp)]
        · simp [hlen q (by simp [hq])]) ((dotN_le _ _ _ b2).trans_lt hR)
      have ih := outs_sound hX hS0 hS hl hnin hn22 hPM hA hR W bs cs ys ok.2 hy.2
      have h1 := row_sound hX hS0 hS hl hnin hn22 hPM ok.1 hy.1
      refine List.Forall₂.cons ?_ ?_
      · show EncO X H S' (1 :: ξs) P.M (_ % Z + c - _, _ % Z + P.rho) y
        simp only [List.map_cons]; rw [u1.1, u2.1]; exact h1
      · show List.Forall₂ _ (outs Z _ P.rho cs (_ / Z) (_ / Z)) ys
        simp only [List.map_cons]; rw [u1.2, u2.2]; exact ih
  | [], [], [], _ :: _, _, hy => by simp [MRows] at hy
  | [], [], _ :: _, _, ok, _ => by simp [RowsOK] at ok
  | [], _ :: _, _, _, ok, _ => by simp [RowsOK] at ok
  | _ :: _, [], _, _, ok, _ => by simp [RowsOK] at ok
  | _ :: _, _ :: _, [], _, ok, _ => by simp [RowsOK] at ok
  | _ :: _, _ :: _, _ :: _, [], _, hy => by simp [MRows] at hy

theorem bif'_true {α : Type} (t f : α) : bif' true t f = t := rfl
theorem bif'_false {α : Type} (t f : α) : bif' false t f = f := rfl

theorem sumR0_eq (l : List (ℕ × ℕ)) (P : PLayer) : linK.sumR0 l P = (l.map Prod.snd).sum * P.Wm := by
  have : ∀ l : List (ℕ × ℕ), (@List.rec (ℕ × ℕ) (fun _ => ℕ) 0 (fun p _ ih => Nat.add p.2 ih) l : ℕ) = (l.map Prod.snd).sum := by
    intro l; induction l with
    | nil => rfl
    | cons p l ih => simp only [List.map_cons, List.sum_cons]; rw [← ih]; rfl
  show Nat.mul _ _ = _; rw [this]; rfl

/-- one linear layer -/
theorem linK_sound (hX : X = 2 * H) {S M nin Z : ℕ} (hS0 : 0 < S) {L : Layer} {P : PLayer} {ξs : List ℝ} {l : List (ℕ × ℕ)} {x ys : List ℝ} {α : Type} {bot v : α} {k : List (ℕ × ℕ) → α}
    (hl : List.Forall₂ (Enc X H S (1 :: ξs) M (2 * nin + 2)) l x) (hnin : l.length = nin) (ok : LayerOK H (off X H (ξs.length + 1)) Z S M nin L P) (hy : MRows L.s x L.W L.b ys)
    (hk : linK bot Z P l k = v) : v = bot ∨ ∃ o, k o = v ∧ List.Forall₂ (EncO X H (S * 2 ^ L.s : ℕ) (1 :: ξs) P.M) o ys := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := ok
  unfold linK at hk
  rw [sumR0_eq, sumA_eq, dotA_eq, dotR_eq, h3, h4] at hk
  simp only [zero_add] at hk
  cases hc : (Nat.ble (Nat.succ (Nat.mul (l.map Prod.fst).sum P.Wm)) Z && Nat.ble (Nat.succ ((l.map Prod.snd).sum * P.Wm)) Z) with
  | false => rw [hc, bif'_false] at hk; exact Or.inl hk.symm
  | true =>
    rw [hc, bif'_true] at hk
    simp only [Bool.and_eq_true, Nat.ble_eq] at hc
    exact Or.inr ⟨_, hk, outs_sound hX hS0 rfl hl hnin h1 h2 hc.1 hc.2 L.W L.b P.C ys h5 hy⟩

/-- adding to the lowest digit -/
theorem add_digit0 (hX0 : 0 < X) {a m : ℕ} (h : a % X + m < X) : (a + m) % X = a % X + m ∧ (a + m) / X = a / X := by
  have := divmod_of_eq hX0 (c := a + m) (q := (a / X : ℕ)) (e := (a % X + m : ℕ)) (by have := Nat.div_add_mod a X; push_cast; zify at this; linarith) (by positivity) (by exact_mod_cast h)
  exact ⟨by exact_mod_cast this.1, by exact_mod_cast this.2⟩

theorem infl_spec (kn U : ℕ) {t : ℝ} (h : |t| ≤ U) : (kn : ℝ) / 2 ^ 23 * |t| ≤ (infl kn U : ℕ) := by
  have := Nat.lt_div_mul_add (a := U * kn) (b := 8388608) (by norm_num)
  have h' : ((U * kn : ℕ) : ℝ) ≤ ((U * kn / 8388608 + 1 : ℕ) : ℝ) * 8388608 := by exact_mod_cast (by omega : U * kn ≤ (U * kn / 8388608 + 1) * 8388608)
  have e : ((infl kn U : ℕ) : ℝ) = ((U * kn / 8388608 + 1 : ℕ) : ℝ) := rfl
  rw [e]
  have h1 : (kn : ℝ) * |t| ≤ kn * U := mul_le_mul_of_nonneg_left h (by positivity)
  rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
  push_cast at h' ⊢; norm_num; linarith

set_option maxHeartbeats 8000000 in
/-- **ReLU.** -/
theorem reluK_sound (hX : X = 2 * H) {S : ℝ} (hS : 0 < S) {ξs : List ℝ} (hξ : ∀ t ∈ ξs, |t| ≤ 1) {M A kn a r : ℕ} {y : ℝ} {α : Type} {bot v : α} {k : ℕ → ℕ → α}
    (hM : 2 * M + (ξs.length + 1) + 2 < H) (h : EncO X H S (1 :: ξs) A (a, r) y)
    (hk : reluK bot X H (ξs.length + 1) (off X H (ξs.length + 1)) M kn a r k = v) :
    v = bot ∨ ∃ a' r', k a' r' = v ∧ Enc X H S (1 :: ξs) (2 * M + (ξs.length + 1) + 2) kn (a', r') (max y 0) := by
  obtain ⟨he, hsm⟩ := h
  simp only at he hsm
  have H0 : 0 < H := by omega
  have X0 : 0 < X := by omega
  have s2 : Small X H A ξs.length (a / X) := hsm.2.2
  set G := val X H ξs (a / X) with hG
  have hG1 : |G| ≤ radD X H ξs.length (a / X) := abs_val_le ξs hξ _
  have hval : val X H (1 :: ξs) a = ((a % X : ℕ) : ℝ) - H + G := by simp only [val, mul_one]; rfl
  unfold reluK at hk
  simp only [Nat.pred_succ] at hk
  change (bif' (Nat.ble (H + (radD X H ξs.length (a / X) + r)) (a % X)) (bif' (Nat.ble (a % X + (radD X H ξs.length (a / X) + r)) (H + M)) (k a (r + infl kn (a % X + (radD X H ξs.length (a / X) + r) - H))) bot)
    (bif' (Nat.ble (a % X + (radD X H ξs.length (a / X) + r)) H) (k (off X H (ξs.length + 1)) 0)
      (bif' (Nat.ble (a % X + (radD X H ξs.length (a / X) + r)) (H + M) && Nat.ble (H + (radD X H ξs.length (a / X) + r)) (a % X + M)) _ bot))) = v at hk
  set c := a % X with hc
  set R := radD X H ξs.length (a / X) + r with hR
  -- `S y` lies within `R` of the centre
  have hy : |S * y - ((c : ℝ) - H)| ≤ R := by
    have : S * y - ((c : ℝ) - H) = (S * y - val X H (1 :: ξs) a) + G := by rw [hval]; ring
    rw [this, hR]; push_cast; exact (abs_add_le _ _).trans (by linarith)
  obtain ⟨y1, y2⟩ := abs_le.1 hy
  have srad : Small X H (radD X H ξs.length (a / X)) ξs.length (a / X) := small_radD s2
  cases h1 : Nat.ble (H + R) c with
  | true =>
    rw [h1, bif'_true] at hk; rw [Nat.ble_eq] at h1
    cases h2 : Nat.ble (c + R) (H + M) with
    | false => rw [h2, bif'_false] at hk; exact Or.inl hk.symm
    | true =>
      rw [h2, bif'_true] at hk; rw [Nat.ble_eq] at h2
      have h1' : (H : ℝ) + R ≤ c := by exact_mod_cast h1
      have h2' : (c : ℝ) + R ≤ H + M := by exact_mod_cast h2
      have pos : 0 ≤ y := by by_contra hneg; push Not at hneg; nlinarith [mul_neg_of_pos_of_neg hS hneg]
      refine Or.inr ⟨a, _, hk, ?_⟩
      rw [max_eq_left pos]
      have hsz : |S * y| ≤ ((c + R - H : ℕ) : ℝ) := by
        rw [abs_of_nonneg (by positivity), Nat.cast_sub (by omega)]; push_cast; linarith
      refine ⟨by have := infl_spec kn _ hsz; show _ ≤ ((r + infl kn (c + R - H) : ℕ) : ℝ); push_cast; linarith, ?_, ?_, ?_, Small.mono (by omega) srad⟩
      · rw [abs_of_nonneg (by positivity)]; push_cast; linarith [(by positivity : (0 : ℝ) ≤ ξs.length), (by positivity : (0 : ℝ) ≤ M)]
      · show c ≤ _; omega
      · show H ≤ c + _; omega
  | false =>
    rw [h1, bif'_false] at hk
    have h1n : ¬ (H + R ≤ c) := by intro h; rw [← Nat.ble_eq] at h; rw [h] at h1; exact absurd h1 (by simp)
    cases h2 : Nat.ble (c + R) H with
    | true =>
      rw [h2, bif'_true] at hk; rw [Nat.ble_eq] at h2
      have h2' : (c : ℝ) + R ≤ H := by exact_mod_cast h2
      have neg : y ≤ 0 := by by_contra hpos; push Not at hpos; nlinarith [mul_pos hS hpos]
      obtain ⟨v0, sm0⟩ := val_off hX H0 (1 :: ξs)
      refine Or.inr ⟨_, _, hk, ?_⟩
      rw [max_eq_right neg]
      refine ⟨?_, by simp; positivity, Small.mono (by omega) sm0⟩
      simp only [List.length_cons] at v0 ⊢; rw [v0]; simp
    | false =>
      rw [h2, bif'_false] at hk
      have h2n : ¬ (c + R ≤ H) := by intro h; rw [← Nat.ble_eq] at h; rw [h] at h2; exact absurd h2 (by simp)
      cases h3 : (Nat.ble (c + R) (H + M) && Nat.ble (H + R) (c + M)) with
      | false => rw [h3, bif'_false] at hk; exact Or.inl hk.symm
      | true =>
        rw [h3, bif'_true] at hk
        simp only [Bool.and_eq_true, Nat.ble_eq] at h3
        obtain ⟨h3, h4⟩ := h3
        obtain ⟨U, hU⟩ : ∃ U, U = c + R - H := ⟨_, rfl⟩
        obtain ⟨V, hV⟩ : ∃ V, V = H + R - c := ⟨_, rfl⟩
        obtain ⟨l, hl⟩ : ∃ l, l = 256 * U / (U + V) := ⟨_, rfl⟩
        obtain ⟨m, hm⟩ : ∃ m, m = (256 - l) * U / 512 + 1 := ⟨_, rfl⟩
        change k (scaleD X H (256 * (c + R - H) / ((c + R - H) + (H + R - c))) (ξs.length + 1) a + ((256 - (256 * (c + R - H) / ((c + R - H) + (H + R - c)))) * (c + R - H) / 512 + 1))
          (((256 * (c + R - H) / ((c + R - H) + (H + R - c))) * r / 256 + 1) + (((256 - (256 * (c + R - H) / ((c + R - H) + (H + R - c)))) * (c + R - H) / 512 + 1) + (ξs.length + 1)) + infl kn (c + R - H)) = v at hk
        rw [← hU, ← hV, ← hl, ← hm] at hk
        have UV0 : 0 < U + V := by omega
        have hl1 : l * (U + V) ≤ 256 * U := by rw [hl]; exact Nat.div_mul_le_self _ _
        have l256 : l ≤ 256 := by
          rw [hl]; apply Nat.div_le_of_le_mul; nlinarith
        have UM : U ≤ M := by omega
        have VM : V ≤ M := by omega
        have RM : R ≤ M := by omega
        have hm1 : 512 * m ≤ (256 - l) * U + 512 := by
          have := Nat.div_mul_le_self ((256 - l) * U) 512; rw [hm]; omega
        have hm2 : (256 - l) * U ≤ 512 * m := by
          have := Nat.lt_div_mul_add (a := (256 - l) * U) (b := 512) (by norm_num); rw [hm]; omega
        have mM : m ≤ M := by
          have : (256 - l) * U ≤ 256 * M := Nat.mul_le_mul (by omega) UM
          have M1 : 1 ≤ M := by omega
          omega
        have smA : Small X H M (ξs.length + 1) a := ⟨by omega, by omega, Small.mono (by omega) srad⟩
        obtain ⟨sc, scS⟩ := scaleD_spec hX l l256 (by omega : M < H) (1 :: ξs) (by intro t ht; rcases List.mem_cons.1 ht with rfl | ht <;> [simp; exact hξ t ht]) a smA
        simp only [List.length_cons] at sc scS
        set q := scaleD X H l (ξs.length + 1) a with hq
        obtain ⟨d1, d2⟩ := add_digit0 X0 (a := q) (m := m) (by have := scS.1; omega)
        have vq : val X H (1 :: ξs) (q + m) = val X H (1 :: ξs) q + m := by simp only [val, d1, d2]; push_cast; ring
        have hsz : |S * max y 0| ≤ (U : ℝ) := by
          have cU : (U : ℝ) = c + R - H := by rw [hU, Nat.cast_sub (by omega)]; push_cast; ring
          have hmax : S * max y 0 = max (S * y) 0 := by rw [mul_max_of_nonneg _ _ hS.le, mul_zero]
          rw [hmax, abs_of_nonneg (le_max_right _ _)]
          exact max_le (by rw [cU]; linarith) (by positivity)
        have hin := infl_spec kn U hsz
        refine Or.inr ⟨_, _, hk, ?_, ?_, ?_, ?_, ?_⟩
        · -- the enclosure
          suffices main : |S * max y 0 - val X H (1 :: ξs) (q + m)| ≤ ((l * r / 256 + 1 + (m + (ξs.length + 1)) : ℕ) : ℝ) by
            show |S * max y 0 - val X H (1 :: ξs) (q + m)| + (kn : ℝ) / 2 ^ 23 * |S * max y 0| ≤ ((l * r / 256 + 1 + (m + (ξs.length + 1)) + infl kn U : ℕ) : ℝ)
            rw [Nat.cast_add _ (infl kn U)]; exact add_le_add main hin
          rw [vq]
          have cU : (U : ℝ) = c + R - H := by rw [hU, Nat.cast_sub (by omega)]; push_cast; ring
          have cV : (V : ℝ) = H + R - c := by rw [hV, Nat.cast_sub (by omega)]; push_cast; ring
          set t := S * y with ht
          have t1 : t ≤ U := by rw [cU]; linarith
          have t2 : -(V : ℝ) ≤ t := by rw [cV]; linarith
          have hmax : S * max y 0 = max t 0 := by rw [mul_max_of_nonneg _ _ hS.le, mul_zero]
          have lr : (l : ℝ) ≤ 256 := by exact_mod_cast l256
          have l0 : (0 : ℝ) ≤ l := by positivity
          have hl1' : (l : ℝ) * (U + V) ≤ 256 * U := by exact_mod_cast hl1
          have hm2' : (256 - (l : ℝ)) * U ≤ 512 * m := by have : (((256 - l) * U : ℕ) : ℝ) ≤ ((512 * m : ℕ) : ℝ) := by exact_mod_cast hm2
                                                          rw [Nat.cast_mul, Nat.cast_sub l256] at this; push_cast at this; exact this
          have lo : 0 ≤ max t 0 - l / 256 * t := by
            rcases le_total t 0 with h | h
            · rw [max_eq_right h]; nlinarith
            · rw [max_eq_left h]; nlinarith
          have hi : max t 0 - l / 256 * t ≤ 2 * m := by
            rcases le_total t 0 with h | h
            · rw [max_eq_right h]; nlinarith
            · rw [max_eq_left h]; nlinarith
          have hr : ((l * r / 256 + 1 : ℕ) : ℝ) ≥ l / 256 * r := by
            have := Nat.lt_div_mul_add (a := l * r) (b := 256) (by norm_num)
            have h' : ((l * r : ℕ) : ℝ) ≤ ((l * r / 256 + 1 : ℕ) : ℝ) * 256 := by exact_mod_cast (by omega : l * r ≤ (l * r / 256 + 1) * 256)
            push_cast at h' ⊢; linarith
          have he' : |(l : ℝ) / 256 * (t - val X H (1 :: ξs) a)| ≤ l / 256 * r := by
            rw [abs_mul, abs_of_nonneg (by positivity)]; exact mul_le_mul_of_nonneg_left he (by positivity)
          have e : S * max y 0 - (val X H (1 :: ξs) q + m) = ((max t 0 - l / 256 * t) - m) + (l / 256 * (t - val X H (1 :: ξs) a) - (val X H (1 :: ξs) q - l / 256 * val X H (1 :: ξs) a)) := by rw [hmax]; ring
          rw [e]; push_cast at hr sc ⊢
          have a1 : |(max t 0 - l / 256 * t) - m| ≤ m := abs_le.2 ⟨by linarith, by linarith⟩
          refine (abs_add_le _ _).trans ?_
          have a2 := abs_sub (l / 256 * (t - val X H (1 :: ξs) a)) (val X H (1 :: ξs) q - l / 256 * val X H (1 :: ξs) a)
          linarith
        · -- the size of the number
          have : (U : ℝ) ≤ M := by exact_mod_cast UM
          refine hsz.trans ?_; push_cast; linarith [(by positivity : (0 : ℝ) ≤ ξs.length), (by positivity : (0 : ℝ) ≤ M)]
        · show (q + m) % X ≤ _; rw [d1]; have := scS.1; omega
        · show H ≤ (q + m) % X + _; rw [d1]; have := scS.2.1; omega
        · show Small X H _ ξs.length ((q + m) / X); rw [d2]; exact Small.mono (by omega) scS.2.2

theorem reluAll_sound (hX : X = 2 * H) {S : ℝ} (hS : 0 < S) {ξs : List ℝ} (hξ : ∀ t ∈ ξs, |t| ≤ 1) {M A kn : ℕ} (hM : 2 * M + (ξs.length + 1) + 2 < H)
    {l : List (ℕ × ℕ)} {ys : List ℝ} (h : List.Forall₂ (EncO X H S (1 :: ξs) A) l ys) {α : Type} {bot v : α} {k : List (ℕ × ℕ) → α}
    (hk : reluAll bot X H (ξs.length + 1) (off X H (ξs.length + 1)) M kn l k = v) :
    v = bot ∨ ∃ o, k o = v ∧ List.Forall₂ (Enc X H S (1 :: ξs) (2 * M + (ξs.length + 1) + 2) kn) o (ys.map fun t => max t 0) := by
  induction h generalizing k with
  | nil => exact Or.inr ⟨[], hk, List.Forall₂.nil⟩
  | @cons p y l ys hp _ ih =>
    change reluK bot X H _ _ M kn p.1 p.2 (fun a r => reluAll bot X H _ _ M kn l fun t => k ((a, r) :: t)) = v at hk
    rcases reluK_sound hX hS hξ hM (a := p.1) (r := p.2) hp hk with h0 | ⟨a', r', h1, h2⟩
    · exact Or.inl h0
    · rcases ih h1 with h0 | ⟨o, h3, h4⟩
      · exact Or.inl h0
      · exact Or.inr ⟨_, h3, List.Forall₂.cons h2 h4⟩

/-- The prepared network belongs to the network; decided once by the kernel. `S`, `M`, `nin`: scale, bound, number of inputs. -/
def NetOK (H n Off Z : ℕ) : ℕ → ℕ → ℕ → List Layer → List PLayer → Prop
  | S, M, nin, L :: Ls, P :: Ps => LayerOK H Off Z S M nin L P ∧ 2 * P.M + n + 2 < H ∧ P.kn = 2 * L.W.length + 2 ∧ NetOK H n Off Z (S * 2 ^ L.s) (2 * P.M + n + 2) L.W.length Ls Ps
  | _, _, _, [], [] => True
  | _, _, _, _, _ => False

/-- scale of the outputs -/
def outScale (S : ℕ) (N : List Layer) : ℕ := N.foldl (fun S L => S * 2 ^ L.s) S

theorem mrows_length {s : ℕ} {x : List ℝ} : ∀ {W : List (List ℤ)} {b : List ℤ} {ys : List ℝ}, MRows s x W b ys → ys.length = W.length
  | [], [], [], _ => rfl
  | _ :: _, _ :: _, _ :: _, h => by simp [mrows_length h.2]
  | [], [], _ :: _, h => by simp [MRows] at h
  | [], _ :: _, _, h => by simp [MRows] at h
  | _ :: _, [], _, h => by simp [MRows] at h
  | _ :: _, _ :: _, [], h => by simp [MRows] at h

/-- **Soundness of the engine.** -/
theorem netK_sound (hX : X = 2 * H) {α : Type} {bot v : α} {Z : ℕ} {ξs : List ℝ} (hξ : ∀ t ∈ ξs, |t| ≤ 1) :
    ∀ (N : List Layer) (Ps : List PLayer) (S M nin : ℕ) (l : List (ℕ × ℕ)) (x y : List ℝ) (k : List (ℕ × ℕ) → α), N ≠ [] → 0 < S →
      NetOK H (ξs.length + 1) (off X H (ξs.length + 1)) Z S M nin N Ps → List.Forall₂ (Enc X H S (1 :: ξs) M (2 * nin + 2)) l x → l.length = nin → MNet N x y →
      netK bot X H (ξs.length + 1) (off X H (ξs.length + 1)) Z Ps l k = v →
      v = bot ∨ ∃ o A, A < H ∧ k o = v ∧ List.Forall₂ (EncO X H (outScale S N : ℕ) (1 :: ξs) A) o y
  | [], _, _, _, _, _, _, _, _, h, _, _, _, _, _, _ => absurd rfl h
  | _ :: _, [], _, _, _, _, _, _, _, _, _, ok, _, _, _, _ => by simp [NetOK] at ok
  | [L], [P], S, M, nin, l, x, y, k, _, hS, ok, hl, hn, hy, hk => by
      rcases linK_sound hX hS hl hn ok.1 hy (k := k) hk with h0 | ⟨o, h1, h2⟩
      · exact Or.inl h0
      · exact Or.inr ⟨o, P.M, ok.1.2.1, h1, by simpa [outScale] using h2⟩
  | [_], _ :: _ :: _, _, _, _, _, _, _, _, _, _, ok, _, _, _, _ => by simp [NetOK] at ok
  | _ :: _ :: _, [_], _, _, _, _, _, _, _, _, _, ok, _, _, _, _ => by simp [NetOK] at ok
  | L :: L' :: Ls, P :: P' :: Ps, S, M, nin, l, x, y, k, _, hS, ok, hl, hn, hy, hk => by
      obtain ⟨z, hz, hy⟩ := hy
      change linK bot Z P l (fun o => reluAll bot X H _ _ P.M P.kn o fun o' => netK bot X H _ _ Z (P' :: Ps) o' k) = v at hk
      rcases linK_sound hX hS hl hn ok.1 hz hk with h0 | ⟨o, h1, h2⟩
      · exact Or.inl h0
      have hS' : 0 < S * 2 ^ L.s := by positivity
      rcases reluAll_sound hX (by exact_mod_cast hS' : (0 : ℝ) < ((S * 2 ^ L.s : ℕ) : ℝ)) hξ ok.2.1 h2 h1 with h0 | ⟨o', h3, h4⟩
      · exact Or.inl h0
      have hlen : o'.length = L.W.length := by rw [h4.length_eq, List.length_map, mrows_length hz]
      rcases netK_sound hX hξ (L' :: Ls) (P' :: Ps) (S * 2 ^ L.s) _ L.W.length o' _ y k (by simp) hS' ok.2.2.2 (by rw [← ok.2.2.1]; exact h4) hlen hy h3 with h0 | h5
      · exact Or.inl h0
      · exact Or.inr (by simpa [outScale] using h5)

end PR
