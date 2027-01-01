import PR.Engine

/-! # Packed numbers: what their digits mean, and why the packed operations are right -/

namespace PR

variable {X H : ℕ}

/-- The value of a packed form at `ξ`: digit `k`, counted from `H`, times `ξ[k]`. -/
def val (X H : ℕ) : List ℝ → ℕ → ℝ
  | [], _ => 0
  | t :: ξ, a => (((a % X : ℕ) : ℝ) - H) * t + val X H ξ (a / X)

/-- `n` digits, each within `M` of `H`, and nothing above them -/
def Small (X H M : ℕ) : ℕ → ℕ → Prop
  | 0, a => a = 0
  | n + 1, a => a % X ≤ H + M ∧ H ≤ a % X + M ∧ Small X H M n (a / X)

theorem off_zero : off X H 0 = 0 := rfl
theorem off_succ (n : ℕ) : off X H (n + 1) = H + X * off X H n := rfl
theorem radD_zero (a : ℕ) : radD X H 0 a = 0 := rfl
theorem radD_succ (n a : ℕ) : radD X H (n + 1) a = ((a % X - H) + (H - a % X)) + radD X H n (a / X) := rfl
theorem scaleD_zero (l a : ℕ) : scaleD X H l 0 a = 0 := rfl
theorem scaleD_succ (l n a : ℕ) : scaleD X H l (n + 1) a = (l * (a % X) + (256 - l) * H) / 256 + X * scaleD X H l n (a / X) := rfl

theorem Small.mono {M M' : ℕ} (h : M ≤ M') : ∀ {n a : ℕ}, Small X H M n a → Small X H M' n a
  | 0, _, ha => ha
  | _ + 1, _, ha => ⟨ha.1.trans (by omega), ha.2.1.trans (by omega), Small.mono h ha.2.2⟩

/-- quotient and remainder of a number given as `X * q + e` over the integers -/
theorem divmod_of_eq (hX : 0 < X) {c : ℕ} {q e : ℤ} (h : (c : ℤ) = X * q + e) (h0 : 0 ≤ e) (h1 : e < X) :
    ((c % X : ℕ) : ℤ) = e ∧ ((c / X : ℕ) : ℤ) = q := by
  have hX' : (0 : ℤ) < X := by exact_mod_cast hX
  constructor
  · rw [Int.natCast_mod, h, Int.mul_add_emod_self_left, Int.emod_eq_of_lt h0 h1]
  · rw [Int.natCast_div, h, Int.mul_add_ediv_left _ _ hX'.ne', Int.ediv_eq_zero_of_lt h0 h1, add_zero]

/-- One term of a linear combination: weight, bound on the digits, packed form. -/
abbrev Term := ℤ × ℕ × ℕ

/-- `Σ |w| M` -/
def wsum (l : List Term) : ℕ := (l.map fun p => p.1.natAbs * p.2.1).sum

theorem sum_bound (l : List Term) (f : Term → ℤ) (hf : ∀ p ∈ l, |f p| ≤ p.2.1) :
    |(l.map fun p => p.1 * f p).sum| ≤ (wsum l : ℤ) := by
  induction l with
  | nil => simp [wsum]
  | cons p l ih =>
    have h1 := ih fun q hq => hf q (List.mem_cons_of_mem _ hq)
    have h2 := hf p (by simp)
    simp only [wsum, List.map_cons, List.sum_cons] at h1 ⊢
    push_cast
    refine (abs_add_le _ _).trans (add_le_add ?_ (by exact_mod_cast h1))
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left h2 (abs_nonneg _)

/-- **Linear combinations of packed forms.** If the digits cannot overflow, the combined number has the combined digits. -/
theorem lin_comb (hX : X = 2 * H) : ∀ (ξ : List ℝ) (l : List Term) (B : ℤ) (c : ℕ),
    (ξ = [] → B = 0) → (∀ p ∈ l, Small X H p.2.1 ξ.length p.2.2) → wsum l + B.natAbs < H →
    (c : ℤ) = (l.map fun p => p.1 * ((p.2.2 : ℤ) - off X H ξ.length)).sum + B + off X H ξ.length →
    val X H ξ c = (l.map fun p => (p.1 : ℝ) * val X H ξ p.2.2).sum + B * ξ.headD 0 ∧ Small X H (wsum l + B.natAbs) ξ.length c
  | [], l, B, c, hB, hl, hw, hc => by
      have hB := hB rfl
      have : (l.map fun p : Term => p.1 * ((p.2.2 : ℤ) - off X H 0)).sum = 0 := by
        apply List.sum_eq_zero; simp only [List.mem_map]; rintro _ ⟨p, hp, rfl⟩
        have : p.2.2 = 0 := hl p hp
        simp [this, off_zero]
      have h2 : (l.map fun p : Term => (p.1 : ℝ) * val X H [] p.2.2).sum = 0 := by
        apply List.sum_eq_zero; simp only [List.mem_map]; rintro _ ⟨p, hp, rfl⟩; simp [val]
      simp only [List.length_nil] at hc
      rw [this, hB, off_zero] at hc
      refine ⟨by rw [h2, hB]; simp [val], ?_⟩
      show c = 0
      exact_mod_cast hc
  | t :: ξ, l, B, c, _, hl, hw, hc => by
      have H0 : 0 < H := by omega
      have X0 : 0 < X := by omega
      set n := ξ.length with hn
      -- split every number into its lowest digit and the rest
      have split : ∀ a : ℕ, (a : ℤ) = X * ((a / X : ℕ) : ℤ) + ((a % X : ℕ) : ℤ) := fun a => by exact_mod_cast (Nat.div_add_mod a X).symm
      set q : ℤ := (l.map fun p => p.1 * (((p.2.2 / X : ℕ) : ℤ) - off X H n)).sum + off X H n with hq
      set e : ℤ := (l.map fun p => p.1 * (((p.2.2 % X : ℕ) : ℤ) - H)).sum + B + H with he
      have hce : (c : ℤ) = X * q + e := by
        rw [hc, List.length_cons, off_succ]
        have : (l.map fun p => p.1 * ((p.2.2 : ℤ) - ((H + X * off X H n : ℕ) : ℤ))).sum =
            X * (l.map fun p => p.1 * (((p.2.2 / X : ℕ) : ℤ) - off X H n)).sum + (l.map fun p => p.1 * (((p.2.2 % X : ℕ) : ℤ) - H)).sum := by
          rw [← List.sum_map_mul_left, ← List.sum_map_add]
          congr 1; apply List.map_congr_left; intro p _
          have := split p.2.2
          calc p.1 * ((p.2.2 : ℤ) - ((H + X * off X H n : ℕ) : ℤ)) = p.1 * ((X * ((p.2.2 / X : ℕ) : ℤ) + ((p.2.2 % X : ℕ) : ℤ)) - ((H + X * off X H n : ℕ) : ℤ)) := by rw [← this]
            _ = _ := by push_cast; ring
        rw [this, hq, he]; push_cast; ring
      have hsum := sum_bound l (fun p => ((p.2.2 % X : ℕ) : ℤ) - H) fun p hp => by
        have := hl p hp; rw [List.length_cons] at this
        rw [abs_le]; constructor <;> [have := this.2.1; have := this.1] <;> (push_cast at *; omega)
      have hBa : |B| = (B.natAbs : ℤ) := Int.abs_eq_natAbs B
      have hb := abs_le.1 hsum
      have hB' := abs_le.1 (le_of_eq hBa)
      have hw' : (wsum l : ℤ) + B.natAbs < H := by exact_mod_cast hw
      have e0 : 0 ≤ e := by rw [he]; linarith [hb.1, hB'.1]
      have hXz : (X : ℤ) = 2 * H := by exact_mod_cast hX
      have e1 : e < X := by rw [he]; linarith [hb.2, hB'.2]
      obtain ⟨hm, hd⟩ := divmod_of_eq X0 hce e0 e1
      -- the remaining digits, by induction
      have ih := lin_comb hX ξ (l.map fun p => (p.1, p.2.1, p.2.2 / X)) 0 (c / X) (fun _ => rfl)
        (by simp only [List.mem_map]; rintro _ ⟨p, hp, rfl⟩; exact (hl p hp).2.2)
        (by have : wsum (l.map fun p => (p.1, p.2.1, p.2.2 / X)) = wsum l := by simp [wsum, Function.comp_def]
            rw [this]; simp; omega)
        (by rw [hd, hq]; simp [Function.comp_def, hn])
      have hwl : wsum (l.map fun p => (p.1, p.2.1, p.2.2 / X)) = wsum l := by simp [wsum, Function.comp_def]
      rw [hwl] at ih
      refine ⟨?_, ?_⟩
      · have hm' : ((c % X : ℕ) : ℝ) = (e : ℝ) := by have := congrArg (Int.cast (R := ℝ)) hm; rwa [Int.cast_natCast] at this
        show (((c % X : ℕ) : ℝ) - H) * t + val X H ξ (c / X) = _
        rw [ih.1, hm', he]; simp only [List.map_map, Function.comp_def, List.headD_cons]; push_cast
        have : (l.map fun p => (p.1 : ℝ) * val X H (t :: ξ) p.2.2).sum = (l.map fun p => (p.1 : ℝ) * (((p.2.2 % X : ℕ) : ℝ) - H)).sum * t + (l.map fun p => (p.1 : ℝ) * val X H ξ (p.2.2 / X)).sum := by
          rw [← List.sum_map_mul_right, ← List.sum_map_add]; congr 1; apply List.map_congr_left; intro p _; simp only [val]; ring
        rw [this]
        have hcast : ((List.map (fun p : Term => p.1 * (((p.2.2 % X : ℕ) : ℤ) - (H : ℤ))) l).sum : ℝ) = (l.map fun p => (p.1 : ℝ) * (((p.2.2 % X : ℕ) : ℝ) - H)).sum := by
          push_cast [List.map_map, Function.comp_def]; rfl
        push_cast at hcast
        rw [hcast]; ring
      · refine ⟨?_, ?_, Small.mono (by simp) ih.2⟩
        · refine Int.ofNat_le.1 ?_; rw [Int.natCast_add, Int.natCast_add, hm, he]; linarith [hb.2, hB'.2]
        · refine Int.ofNat_le.1 ?_; rw [Int.natCast_add, Int.natCast_add, hm, he]; linarith [hb.1, hB'.1]

/-- Under the same conditions the combined number is not negative, so natural-number subtraction is exact. -/
theorem lin_nonneg (hX : X = 2 * H) : ∀ (n : ℕ) (l : List Term) (B : ℤ), (n = 0 → B = 0) → (∀ p ∈ l, Small X H p.2.1 n p.2.2) →
    wsum l + B.natAbs < H → 0 ≤ (l.map fun p => p.1 * ((p.2.2 : ℤ) - off X H n)).sum + B + off X H n
  | 0, l, B, hB, hl, _ => by
      have : (l.map fun p : Term => p.1 * ((p.2.2 : ℤ) - off X H 0)).sum = 0 := by
        apply List.sum_eq_zero; simp only [List.mem_map]; rintro _ ⟨p, hp, rfl⟩
        have : p.2.2 = 0 := hl p hp
        simp [this, off_zero]
      rw [this, hB rfl]; simp
  | n + 1, l, B, _, hl, hw => by
      have split : ∀ a : ℕ, (a : ℤ) = X * ((a / X : ℕ) : ℤ) + ((a % X : ℕ) : ℤ) := fun a => by exact_mod_cast (Nat.div_add_mod a X).symm
      have this : (l.map fun p => p.1 * ((p.2.2 : ℤ) - ((H + X * off X H n : ℕ) : ℤ))).sum =
          X * (l.map fun p => p.1 * (((p.2.2 / X : ℕ) : ℤ) - off X H n)).sum + (l.map fun p => p.1 * (((p.2.2 % X : ℕ) : ℤ) - H)).sum := by
        rw [← List.sum_map_mul_left, ← List.sum_map_add]
        congr 1; apply List.map_congr_left; intro p _
        have := split p.2.2
        calc p.1 * ((p.2.2 : ℤ) - ((H + X * off X H n : ℕ) : ℤ)) = p.1 * ((X * ((p.2.2 / X : ℕ) : ℤ) + ((p.2.2 % X : ℕ) : ℤ)) - ((H + X * off X H n : ℕ) : ℤ)) := by rw [← this]
          _ = _ := by push_cast; ring
      have ih := lin_nonneg hX n (l.map fun p => (p.1, p.2.1, p.2.2 / X)) 0 (fun _ => rfl)
        (by simp only [List.mem_map]; rintro _ ⟨p, hp, rfl⟩; exact (hl p hp).2.2)
        (by have : wsum (l.map fun p => (p.1, p.2.1, p.2.2 / X)) = wsum l := by simp [wsum, Function.comp_def]
            rw [this]; simp; omega)
      simp only [List.map_map, Function.comp_def, add_zero] at ih
      have hsum := sum_bound l (fun p => ((p.2.2 % X : ℕ) : ℤ) - H) fun p hp => by
        have := hl p hp
        rw [abs_le]; constructor <;> [have := this.2.1; have := this.1] <;> (push_cast at *; omega)
      have hb := abs_le.1 hsum
      have hB' := abs_le.1 (le_of_eq (Int.abs_eq_natAbs B))
      have hw' : (wsum l : ℤ) + B.natAbs < H := by exact_mod_cast hw
      have hq := mul_nonneg (by positivity : (0 : ℤ) ≤ X) ih
      rw [off_succ, this, Int.natCast_add, Int.natCast_mul]
      nlinarith [hb.1, hB'.1, hw', hq]

/-- The zero form has value 0. -/
theorem val_off (hX : X = 2 * H) (H0 : 0 < H) (ξ : List ℝ) : val X H ξ (off X H ξ.length) = 0 ∧ Small X H 0 ξ.length (off X H ξ.length) := by
  have := lin_comb hX ξ [] 0 (off X H ξ.length) (fun _ => rfl) (by simp) (by simpa [wsum] using H0) (by simp)
  simpa [wsum] using this

/-- `|value| ≤` sum of the digit distances, when all `|ξ| ≤ 1` -/
theorem abs_val_le (ξ : List ℝ) (hξ : ∀ t ∈ ξ, |t| ≤ 1) (a : ℕ) : |val X H ξ a| ≤ radD X H ξ.length a := by
  induction ξ generalizing a with
  | nil => simp [val, radD_zero]
  | cons t ξ ih =>
    simp only [val, List.length_cons, radD_succ]; push_cast
    refine (abs_add_le _ _).trans (add_le_add ?_ (ih (fun u hu => hξ u (List.mem_cons_of_mem _ hu)) _))
    rw [abs_mul]
    have h1 : |((a % X : ℕ) : ℝ) - H| = ((a % X - H : ℕ) : ℝ) + ((H - a % X : ℕ) : ℝ) := by
      rcases le_total H (a % X) with h | h
      · rw [Nat.sub_eq_zero_of_le h, Nat.cast_sub h, abs_of_nonneg (sub_nonneg.2 (by exact_mod_cast h))]; simp
      · rw [Nat.sub_eq_zero_of_le h, Nat.cast_sub h, abs_of_nonpos (sub_nonpos.2 (by exact_mod_cast h))]; simp
    rw [h1]; exact mul_le_of_le_one_right (by positivity) (hξ t (by simp))

/-- digits are bounded by their sum of distances -/
theorem small_radD {M : ℕ} : ∀ {n a : ℕ}, Small X H M n a → Small X H (radD X H n a) n a
  | 0, _, h => h
  | n + 1, a, h => by
      rw [radD_succ]
      exact ⟨by omega, by omega, Small.mono (by omega) (small_radD h.2.2)⟩

/-- scaling all digits by `l / 256` with rounding down -/
theorem scaleD_spec (hX : X = 2 * H) (l : ℕ) (hl : l ≤ 256) {M : ℕ} (hM : M < H) (ξ : List ℝ) (hξ : ∀ t ∈ ξ, |t| ≤ 1) (a : ℕ) (ha : Small X H M ξ.length a) :
    |val X H ξ (scaleD X H l ξ.length a) - (l : ℝ) / 256 * val X H ξ a| ≤ ξ.length ∧ Small X H (M + 1) ξ.length (scaleD X H l ξ.length a) := by
  induction ξ generalizing a with
  | nil => exact ⟨by simp [val], rfl⟩
  | cons t ξ ih =>
    simp only [List.length_cons] at ha ⊢
    obtain ⟨h1, h2, h3⟩ := ha
    obtain ⟨i1, i2⟩ := ih (fun u hu => hξ u (List.mem_cons_of_mem _ hu)) (a / X) h3
    rw [scaleD_succ]
    set r := a % X; set e := (l * r + (256 - l) * H) / 256 with he
    have X0 : 0 < X := by omega
    -- the new digit is `H + l (r - H) / 256`, rounded down
    have fl := Nat.div_add_mod (l * r + (256 - l) * H) 256
    have ml := Nat.mod_lt (l * r + (256 - l) * H) (by norm_num : 0 < 256)
    rw [← he] at fl
    obtain ⟨m, hmd⟩ : ∃ m, m = (l * r + (256 - l) * H) % 256 := ⟨_, rfl⟩
    rw [← hmd] at fl ml
    have key : (256 : ℤ) * e + m = l * r + (256 - l) * H := by zify [hl] at fl; exact fl
    have bu : e ≤ H + M := by
      apply Nat.div_le_of_le_mul; nlinarith [Nat.mul_le_mul_left l h1, Nat.sub_add_cancel hl]
    have bl : H ≤ e + (M + 1) := by
      zify; have : (H : ℤ) ≤ r + M := by exact_mod_cast h2
      have hl' : (l : ℤ) ≤ 256 := by exact_mod_cast hl
      have hl0 : (0 : ℤ) ≤ l := by positivity
      have mz : (m : ℤ) < 256 := by exact_mod_cast ml
      nlinarith [mul_le_mul_of_nonneg_left this hl0, mul_nonneg (sub_nonneg.2 hl') (by positivity : (0 : ℤ) ≤ M)]
    have eX : e < X := by omega
    have hdm := divmod_of_eq (X := X) X0 (c := e + X * scaleD X H l ξ.length (a / X)) (q := scaleD X H l ξ.length (a / X)) (e := e) (by push_cast; ring) (by positivity) (by exact_mod_cast eX)
    have hm : (e + X * scaleD X H l ξ.length (a / X)) % X = e := by exact_mod_cast hdm.1
    have hd : (e + X * scaleD X H l ξ.length (a / X)) / X = scaleD X H l ξ.length (a / X) := by exact_mod_cast hdm.2
    refine ⟨?_, ?_⟩
    · simp only [val, hm, hd]
      have hr : |((e : ℝ) - H) - (l : ℝ) / 256 * ((r : ℝ) - H)| ≤ 1 := by
        have kr : (256 : ℝ) * e + m = l * r + (256 - l) * H := by exact_mod_cast congrArg (Int.cast (R := ℝ)) key
        have m0 : (0 : ℝ) ≤ m := by positivity
        have m1 : (m : ℝ) < 256 := by exact_mod_cast ml
        rw [abs_le]; constructor <;> linarith
      have : ((e : ℝ) - H) * t + val X H ξ (scaleD X H l ξ.length (a / X)) - (l : ℝ) / 256 * (((r : ℝ) - H) * t + val X H ξ (a / X)) =
          (((e : ℝ) - H) - (l : ℝ) / 256 * ((r : ℝ) - H)) * t + (val X H ξ (scaleD X H l ξ.length (a / X)) - (l : ℝ) / 256 * val X H ξ (a / X)) := by ring
      rw [this]; push_cast
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, add_comm]
      exact add_le_add i1 ((mul_le_mul hr (hξ t (by simp)) (abs_nonneg _) zero_le_one).trans (by norm_num))
    · exact ⟨by rw [hm]; omega, by rw [hm]; exact bl, by rw [hd]; exact i2⟩

end PR
