import PR.NetSound

/-! # Programs: expressions over inputs and network outputs, and their enclosures

Program enclosures carry their own scale `s`, so all program arithmetic is exact; only `max`/`min` are relaxed. -/

namespace PR

/-- arithmetic expressions; variables are the inputs followed by the network's outputs -/
inductive Ex
  | var (i : ℕ)
  | num (neg : Bool) (n m : ℕ)              -- `± n / m`
  | smul (neg : Bool) (n m : ℕ) (e : Ex)    -- `± n / m * e`
  | add (e f : Ex)
  | sub (e f : Ex)
  | mul (e f : Ex)
  | max (e f : Ex)
  | min (e f : Ex)

noncomputable def sgn (neg : Bool) : ℝ := bif neg then -1 else 1

noncomputable def Ex.eval (v : List ℝ) : Ex → ℝ
  | var i => v.getD i 0
  | num neg n m => sgn neg * ((n : ℝ) / m)
  | smul neg n m e => sgn neg * ((n : ℝ) / m) * e.eval v
  | add e f => e.eval v + f.eval v
  | sub e f => e.eval v - f.eval v
  | mul e f => e.eval v * f.eval v
  | max e f => Max.max (e.eval v) (f.eval v)
  | min e f => Min.min (e.eval v) (f.eval v)

/-- `(a, r, s)` encloses `v` at scale `s`. -/
def EncP (X H : ℕ) (ξ : List ℝ) (a r s : ℕ) (v : ℝ) : Prop :=
  0 < s ∧ |(s : ℝ) * v - val X H ξ a| ≤ r ∧ ∃ A, A < H ∧ Small X H A ξ.length a

/-! ## engine -/
section engine
variable {α : Type} (bot : α) (X H n Off : ℕ)

/-- `w₁ a₁ + w₂ a₂` -/
noncomputable def addK (w₁ a₁ w₂ a₂ : ℕ) (k : ℕ → α) : α :=
  bif' (Nat.ble (Nat.succ (Nat.add (Nat.mul w₁ (radD X H n a₁)) (Nat.mul w₂ (radD X H n a₂)))) H)
    (k (Nat.sub (Nat.add (Nat.add (Nat.mul w₁ a₁) (Nat.mul w₂ a₂)) Off) (Nat.mul (Nat.add w₁ w₂) Off))) bot

/-- `w₁ a₁ - w₂ a₂` -/
noncomputable def subK (w₁ a₁ w₂ a₂ : ℕ) (k : ℕ → α) : α :=
  bif' (Nat.ble (Nat.succ (Nat.add (Nat.mul w₁ (radD X H n a₁)) (Nat.mul w₂ (radD X H n a₂)))) H)
    (k (Nat.sub (Nat.add (Nat.mul w₁ a₁) (Nat.mul (Nat.succ w₂) Off)) (Nat.add (Nat.mul w₂ a₂) (Nat.mul w₁ Off)))) bot

/-- common scale of two enclosures -/
noncomputable def scaleK (s₁ s₂ : ℕ) (k : ℕ → ℕ → ℕ → α) : α :=
  bif' (Nat.beq s₁ s₂) (k 1 1 s₁) (bif' (Nat.beq (Nat.mod s₂ s₁) 0) (k (Nat.div s₂ s₁) 1 s₂)
    (bif' (Nat.beq (Nat.mod s₁ s₂) 0) (k 1 (Nat.div s₁ s₂) s₁) (k s₂ s₁ (Nat.mul s₁ s₂))))

/-- `max (· , 0)` with the bound taken from the number itself -/
noncomputable def posK (a r : ℕ) (k : ℕ → ℕ → α) : α :=
  (fun M => bif' (Nat.ble (Nat.succ (Nat.add (Nat.mul 2 M) (Nat.add n 2))) H) (reluK bot X H n Off M 0 a r k) bot) (Nat.add (radD X H n a) r)

noncomputable def mulK (a₁ r₁ s₁ a₂ r₂ s₂ : ℕ) (k : ℕ → ℕ → ℕ → α) : α :=
  (fun (c₁ c₂ : ℤ) R₁ R₂ =>
    bif' (Nat.ble (Nat.succ (Nat.add (Nat.add (Nat.mul c₂.natAbs (radD X H n a₁)) (Nat.mul c₁.natAbs (radD X H n a₂))) (Nat.mul c₁.natAbs c₂.natAbs))) H)
      (k (Int.toNat (c₂ * ((a₁ : ℤ) - Off) + c₁ * ((a₂ : ℤ) - Off) - c₁ * c₂ + Off))
        (Nat.add (Nat.mul R₁ R₂) (Nat.add (Nat.mul (Nat.add c₁.natAbs R₁) r₂) (Nat.add (Nat.mul (Nat.add c₂.natAbs R₂) r₁) (Nat.mul r₁ r₂))))
        (Nat.mul s₁ s₂)) bot)
    (((Nat.mod a₁ X : ℕ) : ℤ) - H) (((Nat.mod a₂ X : ℕ) : ℤ) - H) (radD X H (Nat.pred n) (Nat.div a₁ X)) (radD X H (Nat.pred n) (Nat.div a₂ X))

/-- the `i`-th enclosure of the environment (zero beyond its end) -/
noncomputable def nth (env : List (ℕ × ℕ × ℕ)) : ℕ → ℕ × ℕ × ℕ :=
  @List.rec (ℕ × ℕ × ℕ) (fun _ => ℕ → ℕ × ℕ × ℕ) (fun _ => (Off, 0, 1)) (fun p _ ih i => @Nat.rec (fun _ => ℕ × ℕ × ℕ) p (fun j _ => ih j) i) env

noncomputable def exK (env : List (ℕ × ℕ × ℕ)) (e : Ex) : (ℕ → ℕ → ℕ → α) → α :=
  @Ex.rec (fun _ => (ℕ → ℕ → ℕ → α) → α)
    (fun i k => k (nth Off env i).1 (nth Off env i).2.1 (nth Off env i).2.2)
    (fun neg p m k => bif' (Nat.ble 1 m && Nat.ble (Nat.succ p) H) (k (bif' neg (Nat.sub Off p) (Nat.add Off p)) 0 m) bot)
    (fun neg p m _ ih k => ih fun a r s => bif' (Nat.ble 1 m)
      (bif' neg (subK bot X H n Off 0 Off p a fun b => k b (Nat.mul p r) (Nat.mul m s)) (addK bot X H n Off p a 0 Off fun b => k b (Nat.mul p r) (Nat.mul m s))) bot)
    (fun _ _ ih₁ ih₂ k => ih₁ fun a₁ r₁ s₁ => ih₂ fun a₂ r₂ s₂ => scaleK s₁ s₂ fun w₁ w₂ s => addK bot X H n Off w₁ a₁ w₂ a₂ fun a => k a (Nat.add (Nat.mul w₁ r₁) (Nat.mul w₂ r₂)) s)
    (fun _ _ ih₁ ih₂ k => ih₁ fun a₁ r₁ s₁ => ih₂ fun a₂ r₂ s₂ => scaleK s₁ s₂ fun w₁ w₂ s => subK bot X H n Off w₁ a₁ w₂ a₂ fun a => k a (Nat.add (Nat.mul w₁ r₁) (Nat.mul w₂ r₂)) s)
    (fun _ _ ih₁ ih₂ k => ih₁ fun a₁ r₁ s₁ => ih₂ fun a₂ r₂ s₂ => mulK bot X H n Off a₁ r₁ s₁ a₂ r₂ s₂ k)
    (fun _ _ ih₁ ih₂ k => ih₁ fun a₁ r₁ s₁ => ih₂ fun a₂ r₂ s₂ => scaleK s₁ s₂ fun w₁ w₂ s => subK bot X H n Off w₁ a₁ w₂ a₂ fun d =>
      posK bot X H n Off d (Nat.add (Nat.mul w₁ r₁) (Nat.mul w₂ r₂)) fun p q => addK bot X H n Off w₂ a₂ 1 p fun a => k a (Nat.add (Nat.mul w₂ r₂) q) s)
    (fun _ _ ih₁ ih₂ k => ih₁ fun a₁ r₁ s₁ => ih₂ fun a₂ r₂ s₂ => scaleK s₁ s₂ fun w₁ w₂ s => subK bot X H n Off w₁ a₁ w₂ a₂ fun d =>
      posK bot X H n Off d (Nat.add (Nat.mul w₁ r₁) (Nat.mul w₂ r₂)) fun p q => subK bot X H n Off w₁ a₁ 1 p fun a => k a (Nat.add (Nat.mul w₁ r₁) q) s)
    e
end engine

/-! ## soundness -/
section sound
variable {X H : ℕ} {α : Type} {bot v : α} {ξs : List ℝ}

/-- two-term combination -/
theorem comb2 (hX : X = 2 * H) (w₁ w₂ B : ℤ) {a₁ a₂ A₁ A₂ : ℕ} (h₁ : Small X H A₁ (ξs.length + 1) a₁) (h₂ : Small X H A₂ (ξs.length + 1) a₂)
    (hw : w₁.natAbs * radD X H (ξs.length + 1) a₁ + w₂.natAbs * radD X H (ξs.length + 1) a₂ + B.natAbs < H) {c : ℕ}
    (hc : 0 ≤ w₁ * ((a₁ : ℤ) - off X H (ξs.length + 1)) + w₂ * ((a₂ : ℤ) - off X H (ξs.length + 1)) + B + off X H (ξs.length + 1) →
      (c : ℤ) = w₁ * ((a₁ : ℤ) - off X H (ξs.length + 1)) + w₂ * ((a₂ : ℤ) - off X H (ξs.length + 1)) + B + off X H (ξs.length + 1)) :
    val X H (1 :: ξs) c = w₁ * val X H (1 :: ξs) a₁ + w₂ * val X H (1 :: ξs) a₂ + B ∧ ∃ A, A < H ∧ Small X H A (1 :: ξs).length c := by
  set T : List Term := [(w₁, radD X H (ξs.length + 1) a₁, a₁), (w₂, radD X H (ξs.length + 1) a₂, a₂)] with hT
  have hs : ∀ p ∈ T, Small X H p.2.1 (1 :: ξs).length p.2.2 := by
    simp only [hT, List.mem_cons, List.not_mem_nil, or_false]; rintro p (rfl | rfl)
    · exact small_radD h₁
    · exact small_radD h₂
  have hwT : wsum T + B.natAbs < H := by simp only [wsum, hT, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; omega
  have nn := lin_nonneg hX (ξs.length + 1) T B (by simp) hs hwT
  have e : (T.map fun p => p.1 * ((p.2.2 : ℤ) - off X H (ξs.length + 1))).sum = w₁ * ((a₁ : ℤ) - off X H (ξs.length + 1)) + w₂ * ((a₂ : ℤ) - off X H (ξs.length + 1)) := by
    simp [hT]
  rw [e] at nn
  obtain ⟨h1, h2⟩ := lin_comb hX (1 :: ξs) T B c (by simp) hs hwT (by rw [List.length_cons, e]; exact hc nn)
  refine ⟨?_, _, hwT, h2⟩
  rw [h1]; simp [hT]

theorem addK_sound (hX : X = 2 * H) {w₁ a₁ w₂ a₂ A₁ A₂ : ℕ} (h₁ : Small X H A₁ (ξs.length + 1) a₁) (h₂ : Small X H A₂ (ξs.length + 1) a₂) {k : ℕ → α}
    (hk : addK bot X H (ξs.length + 1) (off X H (ξs.length + 1)) w₁ a₁ w₂ a₂ k = v) :
    v = bot ∨ ∃ a, k a = v ∧ val X H (1 :: ξs) a = w₁ * val X H (1 :: ξs) a₁ + w₂ * val X H (1 :: ξs) a₂ ∧ ∃ A, A < H ∧ Small X H A (1 :: ξs).length a := by
  unfold addK at hk
  cases hc : Nat.ble (Nat.succ (Nat.add (Nat.mul w₁ (radD X H (ξs.length + 1) a₁)) (Nat.mul w₂ (radD X H (ξs.length + 1) a₂)))) H with
  | false => rw [hc, bif'_false] at hk; exact Or.inl hk.symm
  | true =>
    rw [hc, bif'_true] at hk; rw [Nat.ble_eq] at hc
    have hc : w₁ * radD X H (ξs.length + 1) a₁ + w₂ * radD X H (ξs.length + 1) a₂ < H := hc
    refine Or.inr ⟨_, hk, ?_⟩
    have := comb2 hX (w₁ : ℤ) (w₂ : ℤ) 0 h₁ h₂ (by simpa using hc) (c := Nat.sub (Nat.add (Nat.add (Nat.mul w₁ a₁) (Nat.mul w₂ a₂)) (off X H (ξs.length + 1))) (Nat.mul (Nat.add w₁ w₂) (off X H (ξs.length + 1)))) (fun nn => by
      show ((w₁ * a₁ + w₂ * a₂ + off X H (ξs.length + 1) - (w₁ + w₂) * off X H (ξs.length + 1) : ℕ) : ℤ) = _
      rw [Nat.cast_sub (by zify; linarith)]; push_cast; ring)
    simpa using this

theorem subK_sound (hX : X = 2 * H) {w₁ a₁ w₂ a₂ A₁ A₂ : ℕ} (h₁ : Small X H A₁ (ξs.length + 1) a₁) (h₂ : Small X H A₂ (ξs.length + 1) a₂) {k : ℕ → α}
    (hk : subK bot X H (ξs.length + 1) (off X H (ξs.length + 1)) w₁ a₁ w₂ a₂ k = v) :
    v = bot ∨ ∃ a, k a = v ∧ val X H (1 :: ξs) a = w₁ * val X H (1 :: ξs) a₁ - w₂ * val X H (1 :: ξs) a₂ ∧ ∃ A, A < H ∧ Small X H A (1 :: ξs).length a := by
  unfold subK at hk
  cases hc : Nat.ble (Nat.succ (Nat.add (Nat.mul w₁ (radD X H (ξs.length + 1) a₁)) (Nat.mul w₂ (radD X H (ξs.length + 1) a₂)))) H with
  | false => rw [hc, bif'_false] at hk; exact Or.inl hk.symm
  | true =>
    rw [hc, bif'_true] at hk; rw [Nat.ble_eq] at hc
    have hc : w₁ * radD X H (ξs.length + 1) a₁ + w₂ * radD X H (ξs.length + 1) a₂ < H := hc
    refine Or.inr ⟨_, hk, ?_⟩
    have := comb2 hX (w₁ : ℤ) (-(w₂ : ℤ)) 0 h₁ h₂ (by simpa using hc) (c := Nat.sub (Nat.add (Nat.mul w₁ a₁) (Nat.mul (Nat.succ w₂) (off X H (ξs.length + 1)))) (Nat.add (Nat.mul w₂ a₂) (Nat.mul w₁ (off X H (ξs.length + 1))))) (fun nn => by
      show ((w₁ * a₁ + (w₂ + 1) * off X H (ξs.length + 1) - (w₂ * a₂ + w₁ * off X H (ξs.length + 1)) : ℕ) : ℤ) = _
      rw [Nat.cast_sub (by zify; linarith)]; push_cast; ring)
    refine ⟨?_, this.2⟩
    rw [this.1]; push_cast; ring

theorem scaleK_sound {s₁ s₂ : ℕ} (h₁ : 0 < s₁) (h₂ : 0 < s₂) {k : ℕ → ℕ → ℕ → α} (hk : scaleK s₁ s₂ k = v) :
    ∃ w₁ w₂ s, k w₁ w₂ s = v ∧ 0 < s ∧ w₁ * s₁ = s ∧ w₂ * s₂ = s := by
  unfold scaleK at hk
  cases hc : Nat.beq s₁ s₂ with
  | true => rw [hc, bif'_true] at hk; rw [Nat.beq_eq] at hc; exact ⟨1, 1, s₁, hk, h₁, by simp, by simp [hc]⟩
  | false =>
    rw [hc, bif'_false] at hk
    cases h3 : Nat.beq (Nat.mod s₂ s₁) 0 with
    | true =>
      rw [h3, bif'_true] at hk; rw [Nat.beq_eq] at h3
      exact ⟨s₂ / s₁, 1, s₂, hk, h₂, Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h3), by simp⟩
    | false =>
      rw [h3, bif'_false] at hk
      cases h4 : Nat.beq (Nat.mod s₁ s₂) 0 with
      | true =>
        rw [h4, bif'_true] at hk; rw [Nat.beq_eq] at h4
        exact ⟨1, s₁ / s₂, s₁, hk, h₁, by simp, Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h4)⟩
      | false => rw [h4, bif'_false] at hk; exact ⟨s₂, s₁, s₁ * s₂, hk, by positivity, by ring, rfl⟩

theorem posK_sound (hX : X = 2 * H) (hξ : ∀ t ∈ ξs, |t| ≤ 1) {a r s A : ℕ} {y : ℝ} (hs : 0 < s) (hA : Small X H A (ξs.length + 1) a) (h : |(s : ℝ) * y - val X H (1 :: ξs) a| ≤ r)
    {k : ℕ → ℕ → α} (hk : posK bot X H (ξs.length + 1) (off X H (ξs.length + 1)) a r k = v) :
    v = bot ∨ ∃ a' r', k a' r' = v ∧ |(s : ℝ) * Max.max y 0 - val X H (1 :: ξs) a'| ≤ r' ∧ ∃ A, A < H ∧ Small X H A (1 :: ξs).length a' := by
  unfold posK at hk
  cases hc : Nat.ble (Nat.succ (Nat.add (Nat.mul 2 (Nat.add (radD X H (ξs.length + 1) a) r)) (Nat.add (ξs.length + 1) 2))) H with
  | false => simp only [hc] at hk; exact Or.inl hk.symm
  | true =>
    simp only [hc] at hk; rw [Nat.ble_eq] at hc
    have hc : 2 * (radD X H (ξs.length + 1) a + r) + (ξs.length + 1) + 2 < H := by have : 2 * (radD X H (ξs.length + 1) a + r) + (ξs.length + 1 + 2) < H := hc; omega
    rcases reluK_sound hX (by exact_mod_cast hs : (0 : ℝ) < s) hξ hc (A := A) (a := a) (r := r) ⟨h, hA⟩ hk with h0 | ⟨a', r', h1, h2⟩
    · exact Or.inl h0
    · refine Or.inr ⟨a', r', h1, ?_, _, hc, h2.2.2⟩
      have := h2.1; simpa using this

theorem mulK_sound (hX : X = 2 * H) (hξ : ∀ t ∈ ξs, |t| ≤ 1) {a₁ r₁ s₁ a₂ r₂ s₂ : ℕ} {v₁ v₂ : ℝ} (h₁ : EncP X H (1 :: ξs) a₁ r₁ s₁ v₁) (h₂ : EncP X H (1 :: ξs) a₂ r₂ s₂ v₂)
    {k : ℕ → ℕ → ℕ → α} (hk : mulK bot X H (ξs.length + 1) (off X H (ξs.length + 1)) a₁ r₁ s₁ a₂ r₂ s₂ k = v) :
    v = bot ∨ ∃ a r s, k a r s = v ∧ EncP X H (1 :: ξs) a r s (v₁ * v₂) := by
  obtain ⟨p₁, e₁, A₁, _, S₁⟩ := h₁; obtain ⟨p₂, e₂, A₂, _, S₂⟩ := h₂
  unfold mulK at hk; simp only [Nat.pred_succ] at hk
  set c₁ : ℤ := ((Nat.mod a₁ X : ℕ) : ℤ) - H with hc₁
  set c₂ : ℤ := ((Nat.mod a₂ X : ℕ) : ℤ) - H with hc₂
  set R₁ := radD X H ξs.length (Nat.div a₁ X) with hR₁
  set R₂ := radD X H ξs.length (Nat.div a₂ X) with hR₂
  cases hc : Nat.ble (Nat.succ (Nat.add (Nat.add (Nat.mul c₂.natAbs (radD X H (ξs.length + 1) a₁)) (Nat.mul c₁.natAbs (radD X H (ξs.length + 1) a₂))) (Nat.mul c₁.natAbs c₂.natAbs))) H with
  | false => rw [hc, bif'_false] at hk; exact Or.inl hk.symm
  | true =>
    rw [hc, bif'_true] at hk; rw [Nat.ble_eq] at hc
    have hc : c₂.natAbs * radD X H (ξs.length + 1) a₁ + c₁.natAbs * radD X H (ξs.length + 1) a₂ + c₁.natAbs * c₂.natAbs < H := hc
    refine Or.inr ⟨_, _, _, hk, Nat.mul_pos p₁ p₂, ?_, ?_⟩
    all_goals
      have cb := comb2 hX c₂ c₁ (-(c₁ * c₂)) S₁ S₂ (by rw [Int.natAbs_neg, Int.natAbs_mul]; exact hc)
        (c := Int.toNat (c₂ * ((a₁ : ℤ) - off X H (ξs.length + 1)) + c₁ * ((a₂ : ℤ) - off X H (ξs.length + 1)) - c₁ * c₂ + off X H (ξs.length + 1)))
        (fun nn => by rw [Int.toNat_of_nonneg (by linarith)]; ring)
    · rw [cb.1]
      have g₁ : |val X H ξs (Nat.div a₁ X)| ≤ R₁ := abs_val_le ξs hξ _
      have g₂ : |val X H ξs (Nat.div a₂ X)| ≤ R₂ := abs_val_le ξs hξ _
      have v1 : val X H (1 :: ξs) a₁ = c₁ + val X H ξs (Nat.div a₁ X) := by simp only [val, mul_one]; rw [hc₁]; push_cast; rfl
      have v2 : val X H (1 :: ξs) a₂ = c₂ + val X H ξs (Nat.div a₂ X) := by simp only [val, mul_one]; rw [hc₂]; push_cast; rfl
      rw [v1] at e₁ ⊢; rw [v2] at e₂ ⊢
      generalize val X H ξs (Nat.div a₁ X) = G₁ at *; generalize val X H ξs (Nat.div a₂ X) = G₂ at *
      have n₁ : ((c₁.natAbs : ℕ) : ℝ) = |(c₁ : ℝ)| := by rw [Nat.cast_natAbs, Int.cast_abs]
      have n₂ : ((c₂.natAbs : ℕ) : ℝ) = |(c₂ : ℝ)| := by rw [Nat.cast_natAbs, Int.cast_abs]
      set d₁ := (s₁ : ℝ) * v₁ - (c₁ + G₁) with hd₁
      set d₂ := (s₂ : ℝ) * v₂ - (c₂ + G₂) with hd₂
      have e : ((Nat.mul s₁ s₂ : ℕ) : ℝ) * (v₁ * v₂) - ((c₂ : ℝ) * (c₁ + G₁) + c₁ * (c₂ + G₂) + ((-(c₁ * c₂) : ℤ) : ℝ)) = G₁ * G₂ + ((c₁ + G₁) * d₂ + ((c₂ + G₂) * d₁ + d₁ * d₂)) := by
        have : ((Nat.mul s₁ s₂ : ℕ) : ℝ) = s₁ * s₂ := by push_cast [Nat.mul_eq]; ring
        rw [this, hd₁, hd₂]; push_cast; ring
      rw [e]
      have b₁ : |(c₁ : ℝ) + G₁| ≤ c₁.natAbs + R₁ := by rw [n₁]; exact (abs_add_le _ _).trans (add_le_add le_rfl g₁)
      have b₂ : |(c₂ : ℝ) + G₂| ≤ c₂.natAbs + R₂ := by rw [n₂]; exact (abs_add_le _ _).trans (add_le_add le_rfl g₂)
      have final : ((Nat.add (Nat.mul R₁ R₂) (Nat.add (Nat.mul (Nat.add c₁.natAbs R₁) r₂) (Nat.add (Nat.mul (Nat.add c₂.natAbs R₂) r₁) (Nat.mul r₁ r₂))) : ℕ) : ℝ) =
          R₁ * R₂ + ((c₁.natAbs + R₁) * r₂ + ((c₂.natAbs + R₂) * r₁ + r₁ * r₂)) := by
        show ((R₁ * R₂ + ((c₁.natAbs + R₁) * r₂ + ((c₂.natAbs + R₂) * r₁ + r₁ * r₂)) : ℕ) : ℝ) = _
        push_cast; ring
      rw [final]
      refine (abs_add_le _ _).trans (add_le_add ?_ ((abs_add_le _ _).trans (add_le_add ?_ ((abs_add_le _ _).trans (add_le_add ?_ ?_)))))
      · rw [abs_mul]; exact mul_le_mul g₁ g₂ (abs_nonneg _) (by positivity)
      · rw [abs_mul]; exact mul_le_mul b₁ e₂ (abs_nonneg _) (by positivity)
      · rw [abs_mul]; exact mul_le_mul b₂ e₁ (abs_nonneg _) (by positivity)
      · rw [abs_mul]; exact mul_le_mul e₁ e₂ (abs_nonneg _) (by positivity)
    · exact cb.2

/-- the environment encloses the values -/
def EnvOK (X H : ℕ) (ξ : List ℝ) (env : List (ℕ × ℕ × ℕ)) (vs : List ℝ) : Prop := List.Forall₂ (fun p t => EncP X H ξ p.1 p.2.1 p.2.2 t) env vs

theorem nth_sound (hX : X = 2 * H) (H0 : 0 < H) {env : List (ℕ × ℕ × ℕ)} {vs : List ℝ} (h : EnvOK X H (1 :: ξs) env vs) (i : ℕ) :
    EncP X H (1 :: ξs) (nth (off X H (ξs.length + 1)) env i).1 (nth (off X H (ξs.length + 1)) env i).2.1 (nth (off X H (ξs.length + 1)) env i).2.2 (vs.getD i 0) := by
  induction h generalizing i with
  | nil =>
    obtain ⟨v0, sm0⟩ := val_off hX H0 (1 :: ξs)
    refine ⟨Nat.one_pos, ?_, 0, H0, sm0⟩
    show |((1 : ℕ) : ℝ) * ([] : List ℝ).getD i 0 - val X H (1 :: ξs) (off X H (1 :: ξs).length)| ≤ ((0 : ℕ) : ℝ)
    rw [v0]; simp
  | cons hp _ ih => cases i with
    | zero => exact hp
    | succ j => exact ih j

/-- **Soundness of program evaluation.** -/
theorem exK_sound (hX : X = 2 * H) (hξ : ∀ t ∈ ξs, |t| ≤ 1) {env : List (ℕ × ℕ × ℕ)} {vs : List ℝ} (H0 : 0 < H) (henv : EnvOK X H (1 :: ξs) env vs) (e : Ex) :
    ∀ {k : ℕ → ℕ → ℕ → α}, exK bot X H (ξs.length + 1) (off X H (ξs.length + 1)) env e k = v →
      v = bot ∨ ∃ a r s, k a r s = v ∧ EncP X H (1 :: ξs) a r s (e.eval vs) := by
  have offS := (val_off hX H0 (1 :: ξs)).2
  have off0 := (val_off hX H0 (1 :: ξs)).1
  simp only [List.length_cons] at offS off0
  induction e with
  | var i => intro k hk; exact Or.inr ⟨_, _, _, hk, nth_sound hX H0 henv i⟩
  | num neg p m =>
    intro k hk
    change bif' (Nat.ble 1 m && Nat.ble (Nat.succ p) H) (k (bif' neg (off X H (ξs.length + 1) - p) (off X H (ξs.length + 1) + p)) 0 m) bot = v at hk
    cases hc : (Nat.ble 1 m && Nat.ble (Nat.succ p) H) with
    | false => rw [hc, bif'_false] at hk; exact Or.inl hk.symm
    | true =>
      rw [hc, bif'_true] at hk; simp only [Bool.and_eq_true, Nat.ble_eq] at hc
      refine Or.inr ⟨_, _, _, hk, hc.1, ?_⟩
      have m0 : (m : ℝ) ≠ 0 := by have := hc.1; positivity
      have hoff : H ≤ off X H (ξs.length + 1) := by rw [off_succ]; exact Nat.le_add_right _ _
      cases neg with
      | true =>
        have cb := comb2 hX (ξs := ξs) 0 0 (-(p : ℤ)) offS offS (by simpa using hc.2) (c := off X H (ξs.length + 1) - p) (fun _ => by rw [Nat.cast_sub (by omega)]; ring)
        refine ⟨?_, cb.2⟩
        rw [bif'_true, cb.1]; simp only [Ex.eval, sgn, Bool.cond_true]; push_cast; field_simp; simp
      | false =>
        have cb := comb2 hX (ξs := ξs) 0 0 (p : ℤ) offS offS (by simpa using hc.2) (c := off X H (ξs.length + 1) + p) (fun _ => by push_cast; ring)
        refine ⟨?_, cb.2⟩
        rw [bif'_false, cb.1]; simp only [Ex.eval, sgn, Bool.cond_false]; push_cast; field_simp; simp
  | smul neg p m e ih =>
    intro k hk
    rcases ih hk with h0 | ⟨a, r, s, h1, ps, he, A, _, hS⟩
    · exact Or.inl h0
    cases hc : Nat.ble 1 m with
    | false => simp only [hc] at h1; exact Or.inl h1.symm
    | true =>
      simp only [hc] at h1; rw [Nat.ble_eq] at hc
      have m0 : (m : ℝ) ≠ 0 := by positivity
      have key : ∀ (σ : ℝ), |σ| = 1 → |((Nat.mul m s : ℕ) : ℝ) * (σ * ((p : ℝ) / m) * e.eval vs) - σ * (p * val X H (1 :: ξs) a)| ≤ ((Nat.mul p r : ℕ) : ℝ) := by
        intro σ hσ
        have : ((Nat.mul m s : ℕ) : ℝ) * (σ * ((p : ℝ) / m) * e.eval vs) - σ * (p * val X H (1 :: ξs) a) = σ * (p * (s * e.eval vs - val X H (1 :: ξs) a)) := by
          have : ((Nat.mul m s : ℕ) : ℝ) = m * s := by push_cast [Nat.mul_eq]; ring
          rw [this]; field_simp
        rw [this, abs_mul, hσ, one_mul, abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ p)]
        have : ((Nat.mul p r : ℕ) : ℝ) = p * r := by push_cast [Nat.mul_eq]; ring
        rw [this]; exact mul_le_mul_of_nonneg_left he (by positivity)
      cases neg with
      | true =>
        rw [bif'_true, bif'_true] at h1
        rcases subK_sound hX offS hS h1 with h0 | ⟨b, h2, h3, h4⟩
        · exact Or.inl h0
        · refine Or.inr ⟨_, _, _, h2, Nat.mul_pos hc ps, ?_, h4⟩
          have := key (-1) (by simp)
          rw [h3, off0]; simp only [Ex.eval, sgn, Bool.cond_true]
          convert this using 2; push_cast; ring
      | false =>
        rw [bif'_true, bif'_false] at h1
        rcases addK_sound hX hS offS h1 with h0 | ⟨b, h2, h3, h4⟩
        · exact Or.inl h0
        · refine Or.inr ⟨_, _, _, h2, Nat.mul_pos hc ps, ?_, h4⟩
          have := key 1 (by simp)
          rw [h3, off0]; simp only [Ex.eval, sgn, Bool.cond_false]
          convert this using 2; push_cast; ring
  | add e f ih₁ ih₂ =>
    intro k hk
    rcases ih₁ hk with h0 | ⟨a₁, r₁, s₁, hk, p₁, e₁, A₁, _, S₁⟩
    · exact Or.inl h0
    rcases ih₂ hk with h0 | ⟨a₂, r₂, s₂, hk, p₂, e₂, A₂, _, S₂⟩
    · exact Or.inl h0
    obtain ⟨w₁, w₂, s, hk, hs, q₁, q₂⟩ := scaleK_sound p₁ p₂ hk
    rcases addK_sound hX S₁ S₂ hk with h0 | ⟨a, hk, hv, hA⟩
    · exact Or.inl h0
    refine Or.inr ⟨_, _, _, hk, hs, ?_, hA⟩
    have q₁' : (s : ℝ) = w₁ * s₁ := by exact_mod_cast q₁.symm
    have q₂' : (s : ℝ) = w₂ * s₂ := by exact_mod_cast q₂.symm
    have : (s : ℝ) * (e.eval vs + f.eval vs) - val X H (1 :: ξs) a = w₁ * (s₁ * e.eval vs - val X H (1 :: ξs) a₁) + w₂ * (s₂ * f.eval vs - val X H (1 :: ξs) a₂) := by
      rw [hv, mul_add]; nth_rewrite 1 [q₁']; rw [q₂']; ring
    show |(s : ℝ) * (e.eval vs + f.eval vs) - _| ≤ ((w₁ * r₁ + w₂ * r₂ : ℕ) : ℝ)
    rw [this]; push_cast
    refine (abs_add_le _ _).trans (add_le_add ?_ ?_) <;> rw [abs_mul, abs_of_nonneg (by positivity)]
    · exact mul_le_mul_of_nonneg_left e₁ (by positivity)
    · exact mul_le_mul_of_nonneg_left e₂ (by positivity)
  | sub e f ih₁ ih₂ =>
    intro k hk
    rcases ih₁ hk with h0 | ⟨a₁, r₁, s₁, hk, p₁, e₁, A₁, _, S₁⟩
    · exact Or.inl h0
    rcases ih₂ hk with h0 | ⟨a₂, r₂, s₂, hk, p₂, e₂, A₂, _, S₂⟩
    · exact Or.inl h0
    obtain ⟨w₁, w₂, s, hk, hs, q₁, q₂⟩ := scaleK_sound p₁ p₂ hk
    rcases subK_sound hX S₁ S₂ hk with h0 | ⟨a, hk, hv, hA⟩
    · exact Or.inl h0
    refine Or.inr ⟨_, _, _, hk, hs, ?_, hA⟩
    have q₁' : (s : ℝ) = w₁ * s₁ := by exact_mod_cast q₁.symm
    have q₂' : (s : ℝ) = w₂ * s₂ := by exact_mod_cast q₂.symm
    have : (s : ℝ) * (e.eval vs - f.eval vs) - val X H (1 :: ξs) a = w₁ * (s₁ * e.eval vs - val X H (1 :: ξs) a₁) - w₂ * (s₂ * f.eval vs - val X H (1 :: ξs) a₂) := by
      rw [hv, mul_sub]; nth_rewrite 1 [q₁']; rw [q₂']; ring
    show |(s : ℝ) * (e.eval vs - f.eval vs) - _| ≤ ((w₁ * r₁ + w₂ * r₂ : ℕ) : ℝ)
    rw [this]; push_cast
    refine (abs_sub _ _).trans (add_le_add ?_ ?_) <;> rw [abs_mul, abs_of_nonneg (by positivity)]
    · exact mul_le_mul_of_nonneg_left e₁ (by positivity)
    · exact mul_le_mul_of_nonneg_left e₂ (by positivity)
  | mul e f ih₁ ih₂ =>
    intro k hk
    rcases ih₁ hk with h0 | ⟨a₁, r₁, s₁, hk, h₁⟩
    · exact Or.inl h0
    rcases ih₂ hk with h0 | ⟨a₂, r₂, s₂, hk, h₂⟩
    · exact Or.inl h0
    exact mulK_sound hX hξ h₁ h₂ hk
  | max e f ih₁ ih₂ =>
    intro k hk
    rcases ih₁ hk with h0 | ⟨a₁, r₁, s₁, hk, p₁, e₁, A₁, _, S₁⟩
    · exact Or.inl h0
    rcases ih₂ hk with h0 | ⟨a₂, r₂, s₂, hk, p₂, e₂, A₂, _, S₂⟩
    · exact Or.inl h0
    obtain ⟨w₁, w₂, s, hk, hs, q₁, q₂⟩ := scaleK_sound p₁ p₂ hk
    rcases subK_sound hX S₁ S₂ hk with h0 | ⟨d, hk, hv, Ad, _, hAd⟩
    · exact Or.inl h0
    have q₁' : (s : ℝ) = w₁ * s₁ := by exact_mod_cast q₁.symm
    have q₂' : (s : ℝ) = w₂ * s₂ := by exact_mod_cast q₂.symm
    have hd : |(s : ℝ) * (e.eval vs - f.eval vs) - val X H (1 :: ξs) d| ≤ ((w₁ * r₁ + w₂ * r₂ : ℕ) : ℝ) := by
      have : (s : ℝ) * (e.eval vs - f.eval vs) - val X H (1 :: ξs) d = w₁ * (s₁ * e.eval vs - val X H (1 :: ξs) a₁) - w₂ * (s₂ * f.eval vs - val X H (1 :: ξs) a₂) := by
        rw [hv, mul_sub]; nth_rewrite 1 [q₁']; rw [q₂']; ring
      rw [this]; push_cast
      refine (abs_sub _ _).trans (add_le_add ?_ ?_) <;> rw [abs_mul, abs_of_nonneg (by positivity)]
      · exact mul_le_mul_of_nonneg_left e₁ (by positivity)
      · exact mul_le_mul_of_nonneg_left e₂ (by positivity)
    rcases posK_sound hX hξ hs hAd hd hk with h0 | ⟨p, q, hk, hp, Ap, _, hAp⟩
    · exact Or.inl h0
    rcases addK_sound hX S₂ hAp hk with h0 | ⟨a, hk, hva, hA⟩
    · exact Or.inl h0
    refine Or.inr ⟨_, _, _, hk, hs, ?_, hA⟩
    have hm : Max.max (e.eval vs) (f.eval vs) = f.eval vs + Max.max (e.eval vs - f.eval vs) 0 := by
      rcases le_total (e.eval vs) (f.eval vs) with h | h
      · rw [max_eq_right h, max_eq_right (by linarith)]; ring
      · rw [max_eq_left h, max_eq_left (by linarith)]; ring
    have : (s : ℝ) * Max.max (e.eval vs) (f.eval vs) - val X H (1 :: ξs) a = w₂ * (s₂ * f.eval vs - val X H (1 :: ξs) a₂) + (s * Max.max (e.eval vs - f.eval vs) 0 - val X H (1 :: ξs) p) := by
      rw [hva, hm, mul_add]; nth_rewrite 1 [q₂']; push_cast; ring
    show |(s : ℝ) * Max.max (e.eval vs) (f.eval vs) - _| ≤ ((w₂ * r₂ + q : ℕ) : ℝ)
    rw [this]; push_cast
    refine (abs_add_le _ _).trans (add_le_add ?_ hp)
    rw [abs_mul, abs_of_nonneg (by positivity)]; exact mul_le_mul_of_nonneg_left e₂ (by positivity)
  | min e f ih₁ ih₂ =>
    intro k hk
    rcases ih₁ hk with h0 | ⟨a₁, r₁, s₁, hk, p₁, e₁, A₁, _, S₁⟩
    · exact Or.inl h0
    rcases ih₂ hk with h0 | ⟨a₂, r₂, s₂, hk, p₂, e₂, A₂, _, S₂⟩
    · exact Or.inl h0
    obtain ⟨w₁, w₂, s, hk, hs, q₁, q₂⟩ := scaleK_sound p₁ p₂ hk
    rcases subK_sound hX S₁ S₂ hk with h0 | ⟨d, hk, hv, Ad, _, hAd⟩
    · exact Or.inl h0
    have q₁' : (s : ℝ) = w₁ * s₁ := by exact_mod_cast q₁.symm
    have q₂' : (s : ℝ) = w₂ * s₂ := by exact_mod_cast q₂.symm
    have hd : |(s : ℝ) * (e.eval vs - f.eval vs) - val X H (1 :: ξs) d| ≤ ((w₁ * r₁ + w₂ * r₂ : ℕ) : ℝ) := by
      have : (s : ℝ) * (e.eval vs - f.eval vs) - val X H (1 :: ξs) d = w₁ * (s₁ * e.eval vs - val X H (1 :: ξs) a₁) - w₂ * (s₂ * f.eval vs - val X H (1 :: ξs) a₂) := by
        rw [hv, mul_sub]; nth_rewrite 1 [q₁']; rw [q₂']; ring
      rw [this]; push_cast
      refine (abs_sub _ _).trans (add_le_add ?_ ?_) <;> rw [abs_mul, abs_of_nonneg (by positivity)]
      · exact mul_le_mul_of_nonneg_left e₁ (by positivity)
      · exact mul_le_mul_of_nonneg_left e₂ (by positivity)
    rcases posK_sound hX hξ hs hAd hd hk with h0 | ⟨p, q, hk, hp, Ap, _, hAp⟩
    · exact Or.inl h0
    rcases subK_sound hX S₁ hAp hk with h0 | ⟨a, hk, hva, hA⟩
    · exact Or.inl h0
    refine Or.inr ⟨_, _, _, hk, hs, ?_, hA⟩
    have hm : Min.min (e.eval vs) (f.eval vs) = e.eval vs - Max.max (e.eval vs - f.eval vs) 0 := by
      rcases le_total (e.eval vs) (f.eval vs) with h | h
      · rw [min_eq_left h, max_eq_right (by linarith)]; ring
      · rw [min_eq_right h, max_eq_left (by linarith)]; ring
    have : (s : ℝ) * Min.min (e.eval vs) (f.eval vs) - val X H (1 :: ξs) a = w₁ * (s₁ * e.eval vs - val X H (1 :: ξs) a₁) - (s * Max.max (e.eval vs - f.eval vs) 0 - val X H (1 :: ξs) p) := by
      rw [hva, hm, mul_sub]; nth_rewrite 1 [q₁']; push_cast; ring
    show |(s : ℝ) * Min.min (e.eval vs) (f.eval vs) - _| ≤ ((w₁ * r₁ + q : ℕ) : ℝ)
    rw [this]; push_cast
    refine (abs_sub _ _).trans (add_le_add ?_ hp)
    rw [abs_mul, abs_of_nonneg (by positivity)]; exact mul_le_mul_of_nonneg_left e₁ (by positivity)

end sound
end PR
